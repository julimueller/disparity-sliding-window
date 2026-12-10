#!/usr/bin/env python3
"""Open baselines from the paper (Table III/IV): Selective Search and EdgeBoxes, via
opencv-contrib (cv2.ximgproc). Same frames / all-pedestrian recall definition as
dsw_kitti_eval.cpp (best IoU of any proposal per annotation >= threshold).

usage: baselines_eval.py KITTI_ROOT IDS_FILE OUT_DIR EDGE_MODEL [n_ss_frames]
  Selective Search (fast mode, base_k = k, inc_k = k) for k = 200, 500
  EdgeBoxes (alpha=0.65, beta=delta in {0.5,0.7,0.9}, maxBoxes=10000 as in the paper)
"""
import os, sys, time
import numpy as np
import cv2

root, idsf, out, model = sys.argv[1:5]
n_ss = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
tr = os.path.join(root, "training")
ids = open(idsf).read().split()
cv2.setNumThreads(1)


def peds(i):
    g = []
    for l in open(os.path.join(tr, "label_2", i + ".txt")):
        t = l.split()
        if t and t[0] == "Pedestrian":
            x1, y1, x2, y2 = (int(float(v)) for v in t[4:8])
            g.append((x1, y1, x2 - x1, y2 - y1))
    return g


def best_iou(g, boxes):
    if len(boxes) == 0:
        return 0.0
    b = np.asarray(boxes, dtype=np.float64)
    ix = np.maximum(0, np.minimum(g[0] + g[2], b[:, 0] + b[:, 2]) - np.maximum(g[0], b[:, 0]))
    iy = np.maximum(0, np.minimum(g[1] + g[3], b[:, 1] + b[:, 3]) - np.maximum(g[1], b[:, 1]))
    inter = ix * iy
    return float(np.max(inter / (g[2] * g[3] + b[:, 2] * b[:, 3] - inter)))


thr = (0.3, 0.5, 0.7)
rows = []


def evaluate(name, param, fn, frames):
    hit = [0, 0, 0]; n = 0; ppi = 0; t = 0.0
    for i in frames:
        img = cv2.imread(os.path.join(tr, "image_2", i + ".png"))
        t0 = time.perf_counter(); boxes = fn(img); t += time.perf_counter() - t0
        ppi += len(boxes)
        for g in peds(i):
            n += 1; b = best_iou(g, boxes)
            for k in range(3):
                hit[k] += b >= thr[k]
    r = [h / float(n) for h in hit]
    print("%-16s %-5s frames=%3d peds=%3d  R@0.3=%.3f R@0.5=%.3f R@0.7=%.3f  PPI=%6.0f  s/frame=%.3f"
          % (name, param, len(frames), n, r[0], r[1], r[2], ppi / len(frames), t / len(frames)), flush=True)
    rows.append("%s,%s,%d,%d,%.4f,%.4f,%.4f,%.1f,%.2f" % (name, param, len(frames), n, r[0], r[1], r[2],
                                                          ppi / len(frames), 1000 * t / len(frames)))


edge = cv2.ximgproc.createStructuredEdgeDetection(model)


def edgeboxes(beta):
    eb = cv2.ximgproc.createEdgeBoxes(alpha=0.65, beta=beta, maxBoxes=10000)

    def f(img):
        e = edge.detectEdges(np.float32(img) / 255.0)
        o = edge.computeOrientation(e)
        e = edge.edgesNms(e, o)
        r = eb.getBoundingBoxes(e, o)
        return r[0] if isinstance(r, tuple) else r
    return f


def selsearch(k):
    def f(img):
        ss = cv2.ximgproc.segmentation.createSelectiveSearchSegmentation()
        ss.setBaseImage(img)
        ss.switchToSelectiveSearchFast(k, k, 0.8)
        return ss.process()
    return f


for beta in (0.5, 0.7, 0.9):
    evaluate("EdgeBoxes", str(beta), edgeboxes(beta), ids)
for k in (200, 500):
    evaluate("SelectiveSearch", str(k), selsearch(k), ids[:n_ss])

with open(os.path.join(out, "baselines_summary.csv"), "w") as fh:
    fh.write("method,param,frames,pedestrians,recall_iou0.3,recall_iou0.5,recall_iou0.7,mean_ppi,mean_ms\n")
    fh.write("\n".join(rows) + "\n")
