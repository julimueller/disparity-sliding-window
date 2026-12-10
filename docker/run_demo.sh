#!/bin/bash
# Headless demo: KITTI pedestrian proposals with DSW vs. EdgeBoxes / Selective Search.
#   N_FRAMES  (default 100) KITTI training frames with >=1 pedestrian (first ones by id)
#   N_SS      (default 30)  frames for the (slow) Selective Search baseline
#   DATA_DIR  (default /data/kitti) cache; mount a volume there to keep the download
set -u
N_FRAMES=${N_FRAMES:-100}; N_SS=${N_SS:-30}; DATA_DIR=${DATA_DIR:-/data/kitti}; OUT=${OUT:-/data/results}
mkdir -p "$DATA_DIR" "$OUT"
echo "[demo] host load: $(cat /proc/loadavg)  nproc(visible)=$(nproc)"
echo "[demo] 1/4 fetching KITTI object subset ($N_FRAMES frames with pedestrians, HTTP range requests)"
python3 /dsw/docker/fetch_kitti_subset.py "$DATA_DIR" "$N_FRAMES" | grep -v "^\[fetch\] image_" || { echo "[demo] RESULT: FAIL (download)"; exit 1; }
head -n "$N_FRAMES" "$DATA_DIR/ids.txt" > "$OUT/ids.txt"

echo "[demo] 2/4 upstream Python wrapper (dsw_python) smoke test"
python2 /dsw/docker/dsw_python_smoke.py "$DATA_DIR" "$(head -1 "$OUT/ids.txt")" 2>&1 | grep -v "^INFO" ; PY=${PIPESTATUS[0]}

echo "[demo] 3/4 DSW (C++, SGBM params of the upstream test) on $N_FRAMES frames"
/dsw/bin/dsw_kitti_eval "$DATA_DIR" "$OUT/ids.txt" "$OUT" 0.1,0.3,0.5 1.0,0.1 | grep -v "^INFO" ; CPP=${PIPESTATUS[0]}

echo "[demo] 4/4 baselines (opencv-contrib ximgproc): EdgeBoxes on $N_FRAMES frames, Selective Search on $N_SS"
python3 /dsw/docker/baselines_eval.py "$DATA_DIR" "$OUT/ids.txt" "$OUT" /opt/models/model.yml.gz "$N_SS"; BL=$?

python3 /dsw/docker/compare.py "$OUT" $PY $CPP $BL
