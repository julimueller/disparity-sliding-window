# Disparity Sliding Window (DSW, IROS 2018) -- C++ library + Boost.Python wrapper on OpenCV 2.4,
# plus a headless KITTI pedestrian-proposal evaluation against EdgeBoxes / Selective Search.
#
# Build:   docker build --progress=plain -t osrr/julimueller__disparity-sliding-window:demo .
#
# Run the demo (CPU only; downloads ~170 MB of public KITTI object data via HTTP range requests,
# runs SGBM + DSW on 100 frames with pedestrians, the upstream Python wrapper on one frame,
# and the opencv-contrib baselines; prints a measured-vs-paper table and "[demo] RESULT: PASS|FAIL"):
#          docker run --rm --cpus=3 --name osrr_dsw osrr/julimueller__disparity-sliding-window:demo
#          docker run --rm --cpus=3 -v $PWD/kitti_cache:/data -e N_FRAMES=100 -e N_SS=30 \
#              --name osrr_dsw osrr/julimueller__disparity-sliding-window:demo
#   results (CSV, a colour-mapped disparity image) are written to /data/results.
#
# Other entry points:
#          docker run --rm IMG /dsw/bin/dsw_kitti_eval KITTI_ROOT IDS_FILE OUT_DIR 0.1,0.3,0.5 1.0
#          docker run --rm IMG python2 /dsw/docker/dsw_python_smoke.py KITTI_ROOT 000000
# The upstream programs bin/disparity_sliding_window_test and python/dsw_test.py are built/installed
# too, but they use cv::imshow/waitKey and hard-coded /scratch/fs2/KITTI paths (need X11 + that layout).

FROM ubuntu:16.04
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8

# OpenCV 2.4.9 (README: "we used 2.4"), Boost 1.58 (boost::python::numeric still exists), Python 2.7
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config ca-certificates curl \
        libopencv-dev python-opencv python-numpy python-dev \
        libboost-python-dev libboost-iostreams-dev libboost-system-dev \
        python3 python3-dev \
    && rm -rf /var/lib/apt/lists/*

# Baselines: opencv-contrib (ximgproc EdgeBoxes + Selective Search) for Python 3.5 (last pip for 3.5)
RUN curl -fsSL https://bootstrap.pypa.io/pip/3.5/get-pip.py -o /tmp/get-pip.py \
    && python3 /tmp/get-pip.py "pip<21" && rm /tmp/get-pip.py \
    && python3 -m pip install --no-cache-dir numpy==1.18.5 opencv-contrib-python-headless==4.1.2.30 \
    && mkdir -p /opt/models \
    && curl -fsSL -o /opt/models/model.yml.gz \
       https://github.com/opencv/opencv_extra/raw/4.1.2/testdata/cv/ximgproc/model.yml.gz

COPY . /dsw
WORKDIR /dsw

# Upstream CMake build (libraries -> /dsw/lib, binaries -> /dsw/bin), then the headless eval driver.
# Fix: include/pyboost_cvconverter.hpp uses std::cout without <iostream> (newer libstdc++); the upstream
# CMakeLists overwrites CMAKE_CXX_FLAGS, so the forced include is passed through the CXX variable.
# Python 2.7 is forced for PythonLibs (else python3-dev headers are picked up, mismatching boost_python/py2).
RUN mkdir -p build && cd build && CXX="g++ -include iostream" cmake .. -DCMAKE_BUILD_TYPE=Release \
        -DPYTHON_INCLUDE_DIR=/usr/include/python2.7 -DPYTHON_LIBRARY=/usr/lib/x86_64-linux-gnu/libpython2.7.so && make -j3 \
    && cd /dsw && g++ -include iostream -O2 -std=c++11 docker/dsw_kitti_eval.cpp -o bin/dsw_kitti_eval -Iinclude \
         -I/usr/include/python2.7 -Llib -ldisparity_sliding_window \
         $(pkg-config --libs opencv) -lboost_python -lpython2.7 -Wl,-rpath,/dsw/lib

ENV LD_LIBRARY_PATH=/dsw/lib PYTHONPATH=/dsw/lib
CMD ["/dsw/docker/run_demo.sh"]
