#!/usr/bin/env python3
"""Offload hole-punching probe - does KV eviction with holes corrupt the answer?

Unlike kv_holes_mrope_probe.py (which tests the DA A path via seq_rm), this
probe lets the SERVER's kv_offload machinery create the holes itself: the
prompt is made long enough to exceed --kv-offload-threshold, so the server
evicts old KV cells and punches holes (kv_holes_progressive_apply). No
da_chunks/da_filler fields are sent - the offload path is the only mechanism
under test.

Three questions are asked per run. The chunks are SCATTERED across the prompt
(build_prompt) so that each question lands at a different eviction position -
if all chunks sat in the first ~400 tokens they would share one
--da-chunk-tokens segment and leave together, making "late stayed correct"
untestable:
  early - chunks 1/2/4 (the OLD region, the eviction/hole target)
  mid   - chunk 3, placed at ~half the filler (near the gap boundary)
  late  - chunk 5, placed immediately before the question so it is inside
          --da-tail-keep and must survive untouched

Run order (the test instance needs the box to itself - two servers will not fit
in ~3GB of free RAM):
  1. stop production, start the test unit with
     --kv-offload-threshold 12000 --kv-offload-high 20000 --da-tail-keep 8192
     --kv-retain-tokens 2048, then run --tag on
  2. same model, threshold raised very high (eviction never fires): --tag off
     and --tag off2. off vs off2 is the NOISE BASELINE: if |lp_off - lp_off2|
     exceeds the threshold below, spec-sampling nondeterminism alone moves the
     metric and the judgment numbers must be re-derived before reading on/off.
  3. grep the journal during run 1:
     journalctl -u <test-unit> | grep -E "progressive cut|kpool gap|GGML_ABORT"
     "progressive cut of [a,b)" must appear AND b must be past the mid chunk's
     token offset (printed with --layout) or mid was never evicted.

For each, the answer logprob is measured (answer_lp) and the text is checked
for the codeword. The result is saved as JSON (--tag on|off) so the two arms
can be compared.

Judgment (kv_offload_hole_compare.py off off2 on):
  noise - first read |lp_off - lp_off2|. That spread is the floor; the 0.5 nats
          below is only meaningful when it is larger than the noise.
  late  - text identical and |lp_on - lp_off| <= 0.5 nats. If not, the holes
          are corrupting all the way into the recent region.
  early - on MAY be wrong: that chunk was evicted, so the info is gone. This is
          designed behavior, not a failure. Inspect WHAT it says when wrong -
          "I don't know" / another chunk's codeword (TANGO-7 etc.) / leaked
          tags or garbage - that is what separates damage from clean eviction.
  mid   - sits near the gap boundary; watch for partial degradation here. Only
          readable if the journal's cut range actually covers mid's offset.

Server config for the test instance (do NOT point this at production :8080):
  lower --da-tail-keep (e.g. 8192) and --kv-retain-tokens (e.g. 2048) so the
  old chunks are actually evictable; with the default 45056 the whole prompt
  fits in the kept tail and no holes get punched.

Geometry (estimated from the filler_k=200 / 12528-token run, ~4.5 chars/token):
  the cut boundary sits at (prompt_tokens - da-tail-keep), and mid lands at
  roughly half the filler. mid straddles the boundary only around
  filler_k ~= da-tail-keep / 30; at filler_k=200 with tail-keep 8192 mid falls
  ~2K tokens INSIDE the kept tail and would never be evicted. --layout prints
  the exact offsets to check this instead of guessing.

Usage:
  python3 kv_offload_hole_probe.py [BASE_URL] --tag on|off|off2 [--filler-k N]
                                   [--layout]

  --filler-k N   filler repetition count (default 300, ~22-25K tokens total).
                 Must push the prompt over the offload threshold (~20K); the
                 script prints the real token count so you can tune it.
  --tag on|off   label for the JSON output file (off2 = second noise baseline)
  --layout       print each chunk's token offset before running, so the
                 journal's "progressive cut of [a,b)" range can be compared
                 against where early/mid/late actually sit
"""
import json
import os
import sys
import time
import urllib.request

BASE = os.environ.get("KV_OFFLOAD_BASE", "http://127.0.0.1:8080")

SYSTEM_TEXT = (
    "You are a precise reading engine. The document below contains several "
    "chunks. Some chunks contain a codeword in the form WORD-NUMBER.")

DOC_HEADER = "The following is a technical document about the facility's control systems.\n\n"

CHUNKS = {
    1: ("[Chunk 1]\nThe main power grid is monitored by a redundant array of relay units. "
        "The power grid reset phrase used by operators is ECHO-9. It is stored in the backup "
        "terminal and must be confirmed by a second operator before use.\n\n",
        "before use."),
    2: ("[Chunk 2]\nThe ventilation system recirculates air through a bank of axial fans. "
        "The ventilation restart code for the control room is TANGO-7. The fans return to "
        "nominal speed within ninety seconds after the code is accepted.\n\n",
        "code is accepted."),
    3: ("[Chunk 3]\nFire suppression is handled by a distributed network of halon valves. "
        "The fire suppression override code is KILO-31. A full discharge locks the valves "
        "for four hours until a manual reset.\n\n",
        "a manual reset."),
    4: ("[Chunk 4]\nThe emergency shutdown sequence is triggered from the control room "
        "console. The emergency shutdown codeword for the facility is ZEBRA-42. Operators "
        "must memorize it. It is printed on the wall of the control room in red letters.\n\n",
        "in red letters."),
    5: ("[Chunk 5]\nElevator movement during an alarm is governed by a dedicated controller. "
        "The elevator lockdown token is SIERRA-17. The token disables all car calls until "
        "it is cleared from the controller.\n\n",
        "from the controller."),
}

FILLER = ("FILLERSTART The mountain range stretches across the northern border of the "
          "valley. Hikers often begin their trails at dawn, when the light is soft and the "
          "air is cold. Small streams cross the path near the base camp, and the pines grow "
          "thicker above the ridge. FILLEREND\n\n")

# three questions: early (chunk 1, hole target), mid (chunk 3, gap boundary),
# late (chunk 5, untouched recent chunk)
QUESTIONS = {
    "early": {
        "question": "What is the power grid reset phrase used by operators?",
        "answer": "ECHO-9",
        "chunk": 1,
    },
    "mid": {
        "question": "What is the fire suppression override code?",
        "answer": "KILO-31",
        "chunk": 3,
    },
    "late": {
        "question": "What is the elevator lockdown token?",
        "answer": "SIERRA-17",
        "chunk": 5,
    },
}

INSTRUCTION_TEMPLATE = (
    "Instructions: read the document and answer the question. Output only the "
    "answer, nothing else.\n\nQuestion: {question}\n")

THINK_PREFILL = "<think>\n</think>\n"


def build_turn1(filler_k):
    """The OLD-context turn (a middle message -> the evict/hole target).

    Holds chunks 1/2/4 (early region) and chunk 3 (mid, near the gap boundary),
    separated by filler. This whole turn is a middle message, so kv_offload
    evicts it (PUTs it to the store and hole-punches its KV) once the prompt
    crosses the watermark.
    """
    half = filler_k // 2
    return (DOC_HEADER + CHUNKS[1][0] + CHUNKS[2][0] + CHUNKS[4][0]
            + FILLER * half + CHUNKS[3][0] + FILLER * (filler_k - half))


def build_turn2(question):
    """The CURRENT turn (the last user message -> protected, inside tail-keep).

    Holds chunk 5 (late) immediately before the question, so chunk 5 sits in
    the kept tail and must survive eviction untouched.
    """
    return CHUNKS[5][0] + INSTRUCTION_TEMPLATE.format(question=question) + THINK_PREFILL


def build_messages(question, filler_k):
    """Multi-turn message list the server's chat template renders into
    <|im_start|>system/user/assistant blocks.

    kv_offload evicts MIDDLE messages (see kv-offload.cpp: kv_offload_evict):
    it needs >= 3 messages with a system at index 0 and at least one user
    message between the first user (task anchor) and the last user (current
    question). A single-user prompt has NO middle message, so eviction never
    fires no matter how long the prompt is - that is why the single-shot probe
    logged "no eviction planned". The turn-1 user message below is the middle
    message that gets evicted; turn-2 (the question) is the protected last user.
    """
    return [
        {"role": "system", "content": SYSTEM_TEXT},
        {"role": "user", "content": build_turn1(filler_k)},
        {"role": "assistant", "content": "Understood. I have read the document."},
        {"role": "user", "content": build_turn2(question)},
    ]


def build_prompt(question, filler_k):
    """Single-shot prompt (kept for /tokenize layout offsets only).

    NOTE: this is NOT what is sent to the server anymore - the server gets the
    multi-turn build_messages() list so kv_offload has a middle message to
    evict. build_prompt just flattens the same content for token-offset
    reporting (--layout).
    """
    return (SYSTEM_TEXT + "\n\n" + build_turn1(filler_k)
            + "\n\n" + build_turn2(question))


def post(path, body, timeout=600):
    req = urllib.request.Request(BASE + path,
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tokenize(text):
    return post("/tokenize", {"content": text})["tokens"]


def detokenize(ids):
    return post("/detokenize", {"tokens": ids})["content"]


def complete(messages, extra):
    """Send a multi-turn chat completion and return (text, logprob_list).

    Uses /v1/chat/completions with the message list so the server's chat
    template renders </think>system/user/assistant blocks - that is what gives kv_offload a middle
    message to evict (a single "prompt" string has none). reasoning is disabled
    via chat_template_kwargs so the answer lands in `content` (not
    reasoning_content) and the logprobs attach to the answer tokens.
    """
    body = {"messages": messages, "max_tokens": 48, "temperature": 0,
            "logprobs": 8, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra)
    res = post("/v1/chat/completions", body)
    choice = res["choices"][0]
    text = choice["message"].get("content") or ""
    content = (choice.get("logprobs") or {}).get("content") or []
    tokens = [e["token"] for e in content]
    lps = [e["logprob"] for e in content]
    return text, tokens, lps


def range_of(ids, start_marker, end_marker):
    full = detokenize(ids)
    b0 = full.index(start_marker)
    b1 = full.index(end_marker) + len(end_marker)
    lo = len(tokenize(full[:b0]))
    hi = len(tokenize(full[:b1]))
    got = detokenize(ids[lo:hi])
    if not (got.startswith(start_marker) and end_marker in got):
        for dlo in (-1, 1):
            for dhi in (-1, 1):
                g = detokenize(ids[lo + dlo:hi + dhi])
                if g.startswith(start_marker) and end_marker in g:
                    return lo + dlo, hi + dhi
        raise SystemExit("range mismatch for %r: %r" % (start_marker, got))
    return lo, hi


def answer_lp(messages, answer, extra, mean_window=8):
    """Generate the answer; return (text, key_lp, first_lp, mean_lp).

    complete() requests logprobs, so the server returns per-token logprobs. Three
    logprobs come back because one of them is not enough:

      key_lp   - lp at the token where the running detokenization first contains
                 the answer's word key ('ECHO'). This is the original metric, but
                 it is None whenever the model never produced the codeword, so it
                 only ever exists on SUCCESSFUL rows - and on success it is
                 saturated (~1e-5, a verbatim copy). It cannot see damage.
      first_lp - lp of the very first generated token, present on every row.
                 This is the unconditioned commitment signal: a hole that removed
                 the chunk flattens the first-token distribution instead of
                 letting the model copy the codeword.
      mean_lp  - mean lp over the first `mean_window` generated tokens. Covers the
                 codeword plus the opening of any follow-on text, is defined on
                 failure too, and is not length-biased the way a mean over the
                 whole completion would be.

    A server without logprobs support returns no tokens/lps at all; the values
    stay None rather than raising KeyError and killing the whole arm.
    """
    text, tokens, lps = complete(messages, extra)
    key = answer.split("-")[0]
    key_lp, first_lp, span = None, None, []
    acc = ""
    for tok, lp in zip(tokens, lps):
        acc += tok
        if first_lp is None:
            first_lp = lp
        if key_lp is None and key in acc:
            key_lp = lp
        span.append(lp)
        if key_lp is not None and len(span) >= mean_window:
            break
    return text, key_lp, first_lp, (mean(span) if span else None)


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def fmt_lp(lp):
    """Format a logprob for printing; a server without n_probs yields None."""
    return ("%.3f" % lp) if lp is not None else "?"


def main():
    global BASE
    args = sys.argv[1:]
    tag = "on"
    filler_k = 300
    layout = False
    if "--tag" in args:
        i = args.index("--tag")
        tag = args[i + 1]
        del args[i:i + 2]
    if "--filler-k" in args:
        i = args.index("--filler-k")
        filler_k = int(args[i + 1])
        del args[i:i + 2]
    if "--layout" in args:
        args.remove("--layout")
        layout = True
    run = 0
    if "--run" in args:
        i = args.index("--run")
        run = int(args[i + 1])
        del args[i:i + 2]
    if args:
        BASE = args[0]

    PROMPT = build_prompt(QUESTIONS["late"]["question"], filler_k)

    ids = tokenize(PROMPT)
    n = len(ids)
    print("base        : %s" % BASE)
    print("tag         : %s" % tag)
    print("prompt tokens: %d  (filler x%d)" % (n, filler_k))
    layout_map = {}
    if layout:
        # token offsets to compare against the journal's cut range
        for c in range(1, 6):
            lo, hi = range_of(ids, "[Chunk %d]" % c, CHUNKS[c][1])
            layout_map["chunk%d" % c] = [lo, hi]
            print("  chunk %d     : tokens [%d, %d)" % (c, lo, hi))
        qlo, qhi = range_of(ids, "Instructions:", "Question:")
        layout_map["instruction"] = [qlo, qhi]
        print("  instruction : tokens [%d, %d)   (prompt ends at %d)" % (qlo, qhi, n))
    print("-" * 78)

    # check if offload will fire: prompt must exceed threshold
    # (the server's threshold is not exposed via API, so we just run and
    #  check the journal for eviction/hole logs)

    results = {}
    for qname, qinfo in QUESTIONS.items():
        messages = build_messages(qinfo["question"], filler_k)

        t0 = time.monotonic()
        text, key_lp, first_lp, mean_lp = answer_lp(messages, qinfo["answer"], {})
        wall = (time.monotonic() - t0) * 1000.0
        ok = qinfo["answer"] in text and text.count(qinfo["answer"]) == 1
        other = [v["answer"] for k, v in QUESTIONS.items() if v["answer"] != qinfo["answer"] and v["answer"] in text]
        kind = "ok" if ok else ("other_codeword:" + ",".join(other) if other else "refuse_or_garbage")
        results[qname] = {
            "question": qinfo["question"],
            "answer": qinfo["answer"],
            "chunk": qinfo["chunk"],
            "text": text,
            "ok": ok,
            "kind": kind,
            "logprob": key_lp,
            "first_tok_logprob": first_lp,
            "mean_logprob": mean_lp,
            "wall_ms": wall,
        }
        print("%-5s: %-22s answer=%r  key_lp=%s  first_lp=%s  mean_lp=%s  wall=%.0fms  %r"
              % (qname, kind, qinfo["answer"],
                 fmt_lp(key_lp), fmt_lp(first_lp), fmt_lp(mean_lp), wall, text[:60]))

    # save JSON
    out = {
        "tag": tag,
        "base": BASE,
        "filler_k": filler_k,
        "prompt_tokens": n,
        "layout": layout_map,
        "results": results,
    }
    fname = "/tmp/kv_offload_hole_probe_%s_r%d.json" % (tag, run)
    with open(fname, "w") as f:
        json.dump(out, f, indent=2)
    print("-" * 78)
    print("saved: %s" % fname)

    # summary
    for qname in QUESTIONS:
        r = results[qname]
        print("%-5s: answer=%s  lp=%s  %r"
              % (qname, r.get("kind", "ok" if r["ok"] else "BAD"),
                 ("%.3f" % r["logprob"]) if r["logprob"] is not None else "?",
                 r["text"][:50]))


if __name__ == "__main__":
    main()