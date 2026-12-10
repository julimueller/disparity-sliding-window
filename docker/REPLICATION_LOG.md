---
venue: IROS
year: 2018
repo: julimueller__disparity-sliding-window
url: https://github.com/julimueller/disparity-sliding-window
commit: c95dff4
paper: "Disparity Sliding Window: Object Proposals from Disparity Images"
languages: C++, Python 2 (Boost.Python wrapper)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/dsw_kitti_eval.cpp, docker/baselines_eval.py, docker/dsw_python_smoke.py, docker/fetch_kitti_subset.py, docker/compare.py
base_image: ubuntu:16.04
gpu_required: "no"
data: downloaded public KITTI 2D object training subset (labels+calib zips 32 MB, 100 left/right PNG pairs with pedestrians via HTTP range requests, ~220 MB)
demo: SGBM disparity + DSW pedestrian proposals on 100 KITTI frames (208 pedestrians); recall@IoU 0.3/0.5/0.7, PPI, runtime vs paper Table III/IV and vs opencv-contrib EdgeBoxes / Selective Search; Python wrapper smoke test
run_command: docker build --progress=plain -t osrr/julimueller__disparity-sliding-window:demo . && docker run --rm --cpus=3 --name osrr_dsw -v $SCRATCH:/data osrr/julimueller__disparity-sliding-window:demo
result: success
result_detail: "KITTI 100 frames/208 peds: DSW Delta=0.1/0.3/0.5 recall@0.5 = 0.85/0.81/0.81 (paper 0.88/0.85/0.77), 1.1-3.0 ms/frame (paper 2.7-10 ms); EdgeBoxes best 0.77 @0.43-0.48 s, SelectiveSearch 0.40/0.26 @3.6-4.3 s; [demo] RESULT: PASS"
fixes: forced -include iostream via CXX env (pyboost_cvconverter.hpp lacks <iostream>); forced PythonLibs to 2.7 (CMake picked python3 headers -> numpy import_array error); headless C++/Python eval drivers replacing imshow-based demos with hard-coded /scratch paths; clone disparity per config (generate() writes NaNs into its input)
image_size: 1.19 GB
build_minutes: 5
work_minutes: 25
date: "2026-12-06"
---

## Summary
DSW (C++ library + Boost.Python wrapper, OpenCV 2.4) builds on Ubuntu 16.04 with two small build fixes done in the
Dockerfile only. A headless evaluation on 100 public KITTI object frames with pedestrians (SGBM disparity with the exact
parameters of the upstream test program) reproduces the paper's Table III/IV trends: recall at IoU 0.5 of 0.81-0.85
(paper 0.77-0.88), runtime of 1-3 ms per frame excluding SGM (paper 2.7-10 ms), DSW beating EdgeBoxes and Selective Search
(opencv-contrib baselines) at IoU 0.5 while being ~150-3000x faster. CPU only.

## Repository
- `src/disparity_sliding_window.cpp`: LUT of object width/height per disparity (projection of a 0.6 x 1.73 m pedestrian),
  adaptive-step sliding over the disparity image, 6-point homogeneity check.
- `src/disparity_sliding_window_python.cpp`: Boost.Python module `dsw_python`.
- `src/disparity_sliding_window_test.cpp`, `python/dsw_test.py`: KITTI demos with `imshow`/`waitKey` and hard-coded
  `/scratch/fs2/KITTI/...` paths (not headless, no recall aggregation). No unit tests, no Docker, no data bundled.

## Steps
1. Read README/CMake/sources; extracted Table III/IV numbers from the arXiv PDF (1805.06830).
2. Wrote `docker/fetch_kitti_subset.py`: downloads public KITTI label_2/calib zips (S3, no sign-up) and pulls just the
   first 100 training frames with a pedestrian (000000..000383) from the 12 GB image_2/image_3 zips via HTTP Range
   requests (stdlib `zipfile` over a seekable HTTP reader). 100 pairs fetched in ~2 min.
3. Dockerfile on ubuntu:16.04 (OpenCV 2.4.9, Boost 1.58, Python 2.7; python3.5 + `opencv-contrib-python-headless==4.1.2.30`
   + EdgeBoxes model `model.yml.gz` from opencv_extra 4.1.2 for baselines).
4. Build error 1: `pyboost_cvconverter.hpp:55: error: 'cout' is not a member of 'std'` -> upstream CMakeLists overwrites
   CMAKE_CXX_FLAGS, so passed `CXX="g++ -include iostream"`.
5. Build error 2: `disparity_sliding_window_python.cpp:53: error: return-statement with a value, in function returning 'void'`
   (numpy `import_array` compiled against Python 3 headers since python3-dev was installed) -> `-DPYTHON_INCLUDE_DIR=/usr/include/python2.7
   -DPYTHON_LIBRARY=.../libpython2.7.so`. Build then succeeds (lib/, bin/, dsw_python.so).
6. Wrote `docker/dsw_kitti_eval.cpp` (headless version of the upstream test: same SGBM and DSW parameters, PEDESTRIAN
   homogeneity, max_nans 4; recall over all pedestrian annotations incl. occluded, PPI, `generate()` time), `docker/baselines_eval.py`
   (EdgeBoxes alpha 0.65, beta=delta 0.5/0.7/0.9, maxBoxes 10000 as in the paper; Selective Search fast with base_k=inc_k=k, k=200/500),
   `docker/dsw_python_smoke.py` (upstream wrapper + helpers from `python/dsw_test.py` on one frame), `docker/compare.py`.
7. First 5-frame run showed strange numbers for later configs: `generate()` uses `cv::Mat_<float> disparity_copy = disparity_image;`
   (shallow copy), so it writes NaNs into the caller's disparity; the eval now clones the disparity per configuration
   (first configuration was unaffected; results for later ones changed from e.g. R@0.5 0.64 to 1.00 on 5 frames).
8. Full run: 100 frames, Selective Search on the first 30 (slow), `--cpus=3`.

## Result
Host load at start 5.82 / 8.84 / 11.75 (16 cores), at end 6.68 / 7.47 / 10.06; container limited to 3 CPUs (single-threaded code).
```
[python] frame 000000: 3073 proposals in 2.0 ms (incl. conversion); best IoU per pedestrian: 0.54
[eval] frames=100 pedestrians=208 mean SGBM ms/frame=151.2
method  delta sigma  R@0.3  R@0.5  R@0.7   PPI     ms/frame
DSW     0.10  1.00   0.918  0.846  0.601  14399  3.00
DSW     0.30  1.00   0.904  0.812  0.534  3995  1.37
DSW     0.50  1.00   0.899  0.812  0.341  2535  1.08
DSW     0.10  0.10   0.909  0.822  0.534  8637  2.97
DSW     0.30  0.10   0.870  0.760  0.389  2166  1.35
DSW     0.50  0.10   0.861  0.678  0.212  1272  1.07
[demo] ---- measured vs paper (all pedestrians; paper = full KITTI train, sigma=1.0 for DSW) ----
method           param | R@0.3 meas/pap | R@0.5 meas/pap | ms meas/paper      | PPI
DSW              0.1   | 0.918 / 0.95   | 0.846 / 0.88   |      3.0 /    10.0 | 14399
DSW              0.3   | 0.904 / 0.94   | 0.812 / 0.85   |      1.4 /     3.9 | 3995
DSW              0.5   | 0.899 / 0.89   | 0.812 / 0.77   |      1.1 /     2.7 | 2535
EdgeBoxes        0.5   | 0.938 / 0.84   | 0.673 / 0.64   |    447.8 /  4950.0 | 2440
EdgeBoxes        0.7   | 0.957 / 0.85   | 0.774 / 0.66   |    483.8 /  4400.0 | 8134
EdgeBoxes        0.9   | 0.894 / 0.85   | 0.688 / 0.66   |    430.7 /  4150.0 | 9950
SelectiveSearch  200   | 0.871 / 0.59   | 0.403 / 0.17   |   4312.4 /  4220.0 | 3372
SelectiveSearch  500   | 0.677 / 0.41   | 0.258 / 0.10   |   3636.9 /  2630.0 | 1272
[demo] RESULT: PASS
```
- DSW recall within 0.03-0.04 of the paper for Delta 0.1/0.3 and slightly above for 0.5; PPI ~4000 at Delta 0.3 matches the
  paper's "85 % recall with 4000 proposals per image"; sigma 0.1 gives fewer proposals (2166) at lower recall, as in Fig. 8b.
- Runtime 1-3 ms (excl. SGBM 151 ms) vs paper 2.7-10 ms; ordering by Delta reproduced.
- Baselines: DSW beats both at IoU 0.5 (0.81-0.85 vs EdgeBoxes <= 0.77, Selective Search <= 0.40), but at IoU 0.3 EdgeBoxes
  (0.89-0.96) is on par/above DSW here, unlike the paper (0.84-0.85). Our EdgeBoxes/Selective Search are OpenCV re-implementations
  with different settings, so their absolute recall/runtime (EdgeBoxes 0.45 s vs 4.4-4.95 s in the paper) is not directly comparable.
- PASS criteria: all stages exit 0, DSW(Delta 0.3) R@0.5 within 0.10 of 0.85, runtime < 50 ms, DSW best at IoU 0.5.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/julimueller__disparity-sliding-window.git
cd julimueller__disparity-sliding-window
docker build --progress=plain -t osrr/julimueller__disparity-sliding-window:demo .
docker run --rm --cpus=3 --name osrr_dsw -v $PWD/data:/data \
    osrr/julimueller__disparity-sliding-window:demo          # env: N_FRAMES=100 N_SS=30
```
Without a volume the data is fetched into the container (~250 MB). Results CSVs + a colour-mapped disparity go to /data/results.

## Limitations / notes
- Subset only: 100 of 7481 training frames (208 of 4487 pedestrians); Selective Search on 30 frames (62 pedestrians).
- The paper does not state sigma for Table III; sigma = 1.0 (as in Fig. 8a) is compared. "3D filtering" is not in the code and was not used (as in the paper's comparison).
- Upstream GUI programs (`bin/disparity_sliding_window_test`, `python/dsw_test.py`) are built/installed but not run (imshow + hard-coded paths);
  the eval drivers reproduce their logic headlessly and the Python wrapper is exercised with the upstream helper functions.
- Upstream quirk: `generate()` modifies its input disparity image (shallow copy); callers must clone.
- CPU only; GPU not used or needed.
