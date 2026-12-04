#!/usr/bin/env python3
"""Compare kv_offload_hole_probe.py arms and apply the judgment rules.

Usage:
  python3 kv_offload_hole_compare.py off off2 on [--dir /tmp]

off vs off2 is printed first as the NOISE BASELINE: same config, two runs. If
|lp_off - lp_off2| exceeds the tolerance for a question, the on/off delta for
that question cannot be read as hole damage - spec sampling can move the metric
even at temperature 0, and the tolerance must be re-derived before trusting it.
"""
import json
import os
import sys

TOL = 0.5  # nats, |lp_on - lp_off| tolerance for `late`


def load(tag, d, run=0):
    path = os.path.join(d, "kv_offload_hole_probe_%s_r%d.json" % (tag, run))
    with open(path) as f:
        return json.load(f)


def fmt(v):
    return "%.3f" % v if isinstance(v, (int, float)) else "?"


def delta(a, b):
    la, lb = a.get("logprob"), b.get("logprob")
    if la is None or lb is None:
        return None
    return lb - la


def pair(name, a, b):
    ra, rb = a["results"][name], b["results"][name]
    d = delta(ra, rb)
    same = ra["text"] == rb["text"]
    print("%-5s  %-28r  %-28r  same_text=%-5s  dlp=%s"
          % (name, ra["text"][:26].replace("\n", " "),
             rb["text"][:26].replace("\n", " "), same,
             ("%+.3f" % d) if d is not None else "?"))
    return d, same


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = "/tmp"
    if "--dir" in sys.argv:
        d = sys.argv[sys.argv.index("--dir") + 1]
        args = [a for a in args if a != d]
    run = 0
    if "--run" in sys.argv:
        i = sys.argv.index("--run")
        run = int(sys.argv[i + 1])
        args = [a for a in args if a != sys.argv[i + 1]]
    if len(args) < 2:
        raise SystemExit(__doc__)

    tags = args
    data = {t: load(t, d, run) for t in tags}
    noise_tag, on_tag = tags[0], tags[-1]

    print("dir         : %s" % d)
    print("tags        : %s" % ", ".join(
        "%s (%d tok)" % (t, data[t].get("prompt_tokens", 0)) for t in tags))
    if len(set(data[t].get("filler_k") for t in tags)) > 1:
        print("WARNING     : filler_k differs between arms - deltas are meaningless")
    print("-" * 78)

    print("NOISE BASELINE  %s vs %s" % (noise_tag, tags[1]))
    noise = {}
    for q in data[noise_tag]["results"]:
        noise[q] = pair(q, data[noise_tag], data[tags[1]])
    widest = max((abs(v[0]) for v in noise.values() if v[0] is not None), default=0.0)
    print("widest noise   : %.3f nats   (tolerance %.2f)" % (widest, TOL))
    if widest > TOL:
        print("  -> noise exceeds the tolerance; re-derive the threshold before "
              "reading on/off as damage")
    print("-" * 78)

    print("COMPARISON     %s vs %s" % (noise_tag, on_tag))
    verdicts = {}
    for q in data[noise_tag]["results"]:
        ra, rb = data[noise_tag]["results"][q], data[on_tag]["results"][q]
        dlp = delta(ra, rb)
        same = ra["text"] == rb["text"]
        kind_off = ra.get("kind", "ok" if ra["ok"] else "BAD")
        kind_on = rb.get("kind", "ok" if rb["ok"] else "BAD")
        print("%-5s  %s -> %s  lp %s -> %s  dlp=%s  same_text=%-5s"
              % (q, kind_off, kind_on,
                 fmt(ra.get("logprob")), fmt(rb.get("logprob")),
                 ("%+.3f" % dlp) if dlp is not None else "?", same))
        print("      off: %r" % ra["text"][:70].replace("\n", " "))
        print("      on : %r" % rb["text"][:70].replace("\n", " "))
        noise_q = noise.get(q, (None,))[0]
        floor = abs(noise_q) if noise_q is not None else TOL
        if q == "late":
            verdicts[q] = ("PASS" if (same and dlp is not None and abs(dlp) <= TOL)
                           else "FAIL - holes reached the recent region")
        elif q == "early":
            verdicts[q] = ("expected degradation (%s) - inspect wording above"
                           % kind_on if kind_on != "ok" else "still correct (eviction did not fire?)")
        else:
            verdicts[q] = ("unchanged (dlp %s within the %.3f noise floor)"
                           % (fmt(dlp), floor)
                           if (same and dlp is not None and abs(dlp) <= floor)
                           else "watch - degradation past the noise floor (%s)" % kind_on)
    print("-" * 78)
    for q, v in verdicts.items():
        print("%-5s: %s" % (q, v))
    print("next: confirm the journal's 'progressive cut of [a,b)' range covers "
          "the mid chunk offset (probe --layout), else mid was never evicted")


if __name__ == "__main__":
    main()