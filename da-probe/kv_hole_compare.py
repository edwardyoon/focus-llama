#!/usr/bin/env python3
"""Compare kv_offload_hole_probe JSON arms (on vs off vs off2).

Reads /tmp/kv_offload_hole_probe_<tag>.json for each tag given on the command
line and prints, per question, the answer text, ok flag, and the three logprob
metrics (key_lp / first_lp / mean_lp) side by side, plus the on-vs-baseline
delta. The baseline is the first "off*" tag; "on" is the evicting arm.

Judgment (see the probe docstring):
  late  - on == off text and |on - off| lp within noise (off vs off2 spread).
  early - on MAY be wrong (chunk evicted); inspect WHAT it says.
  mid   - near the gap boundary; watch for partial degradation.

Usage:
  python3 kv_hole_compare.py on off off2
"""
import json
import sys

TAGS = sys.argv[1:] or ["on", "off", "off2"]


def load(tag):
    path = "/tmp/kv_offload_hole_probe_%s.json" % tag
    try:
        return json.load(open(path))
    except (OSError, ValueError) as e:
        print("!! cannot load %s: %s" % (path, e))
        return None


def fmt(lp):
    return ("%.3f" % lp) if lp is not None else "  ?  "


def main():
    data = {t: load(t) for t in TAGS}
    tags = [t for t in TAGS if data[t]]
    if not tags:
        print("no JSON found")
        sys.exit(1)

    baseline = next((t for t in tags if t.startswith("off")), tags[0])
    on = next((t for t in tags if t == "on"), None)

    # noise band: spread between the off* arms
    off_tags = [t for t in tags if t.startswith("off")]
    print("baseline=%s  on=%s  off-noise arms=%s" % (baseline, on, off_tags))
    print("=" * 100)

    questions = list(data[tags[0]]["results"].keys())
    for q in questions:
        r0 = data[tags[0]]["results"][q]
        print("\n[%s]  chunk %s  answer=%s" % (q, r0.get("chunk"), r0.get("answer")))
        for t in tags:
            r = data[t]["results"].get(q, {})
            print("  %-6s ok=%-5s key=%s first=%s mean=%s  %r"
                  % (t, r.get("ok"), fmt(r.get("logprob")),
                     fmt(r.get("first_tok_logprob")), fmt(r.get("mean_logprob")),
                     (r.get("text") or "")[:44]))
        # delta vs baseline
        if on and on in data and baseline in data:
            ro = data[on]["results"].get(q, {})
            rb = data[baseline]["results"].get(q, {})
            same = ro.get("text") == rb.get("text")
            for metric in ("logprob", "first_tok_logprob", "mean_logprob"):
                vo, vb = ro.get(metric), rb.get(metric)
                d = (vo - vb) if (vo is not None and vb is not None) else None
                print("    on-vs-%s %s: %s" %
                      (baseline, metric,
                       ("%+.3f" % d) if d is not None else "?"))
            print("    text identical: %s" % same)

    # noise band summary (off vs off2)
    if len(off_tags) >= 2:
        print("\n" + "=" * 100)
        print("NOISE BAND (off-arm spread, same config twice):")
        for q in questions:
            vals = []
            for t in off_tags:
                r = data[t]["results"].get(q, {})
                vals.append(r.get("mean_logprob"))
            vals = [v for v in vals if v is not None]
            if len(vals) >= 2:
                print("  %-6s mean_lp spread = %.3f" % (q, max(vals) - min(vals)))


if __name__ == "__main__":
    main()