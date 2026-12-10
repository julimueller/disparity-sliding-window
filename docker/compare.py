#!/usr/bin/env python3
"""Print measured vs. paper (Table III / IV) and the PASS/FAIL line."""
import csv, os, sys
out, py, cpp, bl = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
paper = {("DSW", "0.1"): (0.95, 0.88, 10.0), ("DSW", "0.3"): (0.94, 0.85, 3.9), ("DSW", "0.5"): (0.89, 0.77, 2.7),
         ("SelectiveSearch", "200"): (0.59, 0.17, 4220), ("SelectiveSearch", "500"): (0.41, 0.10, 2630),
         ("EdgeBoxes", "0.5"): (0.84, 0.64, 4950), ("EdgeBoxes", "0.7"): (0.85, 0.66, 4400),
         ("EdgeBoxes", "0.9"): (0.85, 0.66, 4150)}
rows = []
if os.path.exists(os.path.join(out, "dsw_summary.csv")):
    for r in csv.DictReader(open(os.path.join(out, "dsw_summary.csv"))):
        if abs(float(r["sigma"]) - 1.0) < 1e-6:
            rows.append(("DSW", "%.1f" % float(r["delta"]), r))
if os.path.exists(os.path.join(out, "baselines_summary.csv")):
    for r in csv.DictReader(open(os.path.join(out, "baselines_summary.csv"))):
        rows.append((r["method"], r["param"], r))
print("[demo] ---- measured vs paper (all pedestrians; paper = full KITTI train, sigma=1.0 for DSW) ----")
print("%-16s %-5s | %-14s | %-14s | %-18s | %s" % ("method", "param", "R@0.3 meas/pap", "R@0.5 meas/pap", "ms meas/paper", "PPI"))
res = {}
for m, p, r in rows:
    pp = paper.get((m, p), (float("nan"),) * 3)
    r3, r5, ms = float(r["recall_iou0.3"]), float(r["recall_iou0.5"]), float(r["mean_ms"])
    res[(m, p)] = (r3, r5, ms)
    print("%-16s %-5s | %.3f / %.2f   | %.3f / %.2f   | %8.1f / %7.1f | %.0f"
          % (m, p, r3, pp[0], r5, pp[1], ms, pp[2], float(r["mean_ppi"])))
ok = py == 0 and cpp == 0 and bl == 0 and ("DSW", "0.3") in res
reasons = []
if ok:
    d = res[("DSW", "0.3")]
    if abs(d[1] - 0.85) > 0.10: reasons.append("DSW(0.3) R@0.5 %.3f not within 0.10 of paper 0.85" % d[1])
    if d[2] > 50: reasons.append("DSW runtime %.1f ms > 50 ms" % d[2])
    eb = max(v[1] for k, v in res.items() if k[0] == "EdgeBoxes")
    ss = max(v[1] for k, v in res.items() if k[0] == "SelectiveSearch")
    if not d[1] > max(eb, ss): reasons.append("DSW does not beat baselines at IoU 0.5")
else:
    reasons.append("a stage failed (python=%d cpp=%d baselines=%d)" % (py, cpp, bl))
print("[demo] RESULT: %s%s" % ("PASS" if not reasons else "FAIL", "" if not reasons else " (" + "; ".join(reasons) + ")"))
sys.exit(0 if not reasons else 1)
