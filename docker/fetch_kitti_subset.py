#!/usr/bin/env python3
"""Fetch a small public subset of the KITTI 2D object benchmark (training split)
without downloading the 12 GB image zips: labels+calib zips are downloaded
(~32 MB), then only the selected left/right PNGs are pulled out of the remote
image zips with HTTP Range requests (zipfile over a seekable HTTP reader).

Selection: the first N training frames (sorted by id) that contain at least
one 'Pedestrian' label (the paper evaluates the pedestrian class).

usage: fetch_kitti_subset.py OUT_DIR [N=100]
  -> OUT_DIR/training/{image_2,image_3,calib,label_2}/<id>.*
"""
import io, os, sys, zipfile, urllib.request

BASE = "https://s3.eu-central-1.amazonaws.com/avg-kitti/"


class HttpFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(req).headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0: n = self.size - self.pos
        if n == 0 or self.pos >= self.size: return b""
        end = min(self.pos + n, self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": "bytes=%d-%d" % (self.pos, end)})
        for attempt in range(5):
            try:
                data = urllib.request.urlopen(req, timeout=60).read(); break
            except Exception:
                if attempt == 4: raise
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


def main():
    out = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    tr = os.path.join(out, "training")
    dl = os.path.join(out, "_zips"); os.makedirs(dl, exist_ok=True)
    for z in ("data_object_label_2", "data_object_calib"):
        p = os.path.join(dl, z + ".zip")
        if not os.path.exists(p):
            print("[fetch] downloading", z); urllib.request.urlretrieve(BASE + z + ".zip", p)
        with zipfile.ZipFile(p) as zf:
            zf.extractall(out, [m for m in zf.namelist() if m.startswith("training/")])
    lbl = os.path.join(tr, "label_2")
    ids = []
    for f in sorted(os.listdir(lbl)):
        with open(os.path.join(lbl, f)) as fh:
            if any(l.split()[0] == "Pedestrian" for l in fh if l.strip()):
                ids.append(f[:-4])
        if len(ids) >= n: break
    print("[fetch] selected %d frames with pedestrians (%s .. %s)" % (len(ids), ids[0], ids[-1]))
    for z, sub in (("data_object_image_2", "image_2"), ("data_object_image_3", "image_3")):
        os.makedirs(os.path.join(tr, sub), exist_ok=True)
        todo = [i for i in ids if not os.path.exists(os.path.join(tr, sub, i + ".png"))]
        if not todo: continue
        zf = zipfile.ZipFile(io.BufferedReader(HttpFile(BASE + z + ".zip"), 1 << 20))
        for k, i in enumerate(todo):
            name = "training/%s/%s.png" % (sub, i)
            data = zf.read(name)
            with open(os.path.join(tr, sub, i + ".png"), "wb") as fh: fh.write(data)
            if k % 20 == 0: print("[fetch] %s %d/%d" % (sub, k + 1, len(todo)), flush=True)
    with open(os.path.join(out, "ids.txt"), "w") as fh: fh.write("\n".join(ids) + "\n")
    print("[fetch] done")


if __name__ == "__main__":
    main()
