#!/usr/bin/env python2
"""Smoke test of the upstream Python wrapper (dsw_python, Boost.Python, OpenCV 2.4 cv2),
following python/dsw_test.py but headless: one KITTI frame, SGBM -> DSW -> best IoU per pedestrian.
usage: python2 dsw_python_smoke.py KITTI_ROOT FRAME_ID"""
import os, sys, time
import numpy as np, cv2
import dsw_python
sys.path.insert(0, "/dsw/python")
from dsw_test import readKittiLabels, readKittiCalib, bb_intersection_over_union, Hyp  # upstream helpers

root, fid = sys.argv[1], sys.argv[2]
tr = os.path.join(root, "training")
labels = [l for l in readKittiLabels(os.path.join(tr, "label_2", fid + ".txt")) if l.l_type == "Pedestrian"]
calib = readKittiCalib(os.path.join(tr, "calib", fid + ".txt"))
L = cv2.imread(os.path.join(tr, "image_2", fid + ".png"), -1)
R = cv2.imread(os.path.join(tr, "image_3", fid + ".png"), -1)
sgm = cv2.StereoSGBM(2, 112, 5, 8*3*25, 32*3*25, 1, 0, 10, 100, 32, False)
d = np.uint16(sgm.compute(L, R)).astype(np.float32) / 16.0
d[d == 1.0] = np.nan
dsw = dsw_python.DisparitySlidingWindowWrapper(0.6, 1.73, 2.88, 10, 200, 10, 4, 1.0, 0.3, 1)
dsw.initLookUpTable(calib.tx, calib.k_left, np.zeros((5, 1)), 0., 114., 1. / 16.)
t0 = time.time(); rects = dsw.generate_py(d, calib.tx); dt = (time.time() - t0) * 1000
best = []
for l in labels:
    b = 0.
    for r in rects:
        h = Hyp(); h.x, h.y, h.w, h.h = r[0], r[1], int(r[2]), int(r[3])
        b = max(b, bb_intersection_over_union(l, h))
    best.append(b)
print("[python] frame %s: %d proposals in %.1f ms (incl. conversion); best IoU per pedestrian: %s"
      % (fid, len(rects), dt, " ".join("%.2f" % b for b in best)))
sys.exit(0 if len(rects) > 0 and max(best) >= 0.5 else 1)
