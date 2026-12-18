import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "motmetrics", "lap"], check=True)

import glob, os, re, shutil
from collections import Counter, defaultdict
import cv2, numpy as np, pandas as pd, requests, motmetrics as mm
from ultralytics import YOLO

OUT, VID = "/kaggle/working", "/tmp/videos"
SIZE, CONF = 1024, 0.1
NAMES = {0: "bee", 1: "pollen-bee", 2: "drone", 3: "wasp"}
WANT = ["20230711b", "yt5"]          # the unseen hive, then the outside footage
os.makedirs(VID, exist_ok=True)
os.makedirs(f"{OUT}/tracking", exist_ok=True)

# 1. copy the videos and reference tracks from the uploaded dataset
# (Mendeley blocks scripted downloads, so the files were downloaded in a browser and added as a Kaggle dataset)
found = glob.glob("/kaggle/input/**/*.mp4", recursive=True) + glob.glob("/kaggle/input/**/tracks_*.txt", recursive=True)
assert found, "Add the bee-tracking-videos dataset with Add Input"
for p in found:
    shutil.copy(p, VID)
    print(f"{os.path.basename(p)}: {os.path.getsize(p) / 1e6:.1f} MB")

best = [p for p in glob.glob("/kaggle/input/**/unseen/weights/best.pt", recursive=True)]
assert best, "Add the output of 03_train with Add Input"
print("model:", best[0])

def overlap_cost(a, b):
    # 1 - IoU for every pair of boxes (x, y, w, h); pairs overlapping less than half don't match
    if not len(a) or not len(b):
        return np.empty((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    w = np.clip(np.minimum(a[..., 0] + a[..., 2], b[..., 0] + b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 1] + a[..., 3], b[..., 1] + b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = w * h
    cost = 1 - inter / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter)
    cost[cost > 0.5] = np.nan
    return cost

def read_tracks(path):
    t = pd.read_csv(path, sep=r"[,\s]+", header=None, engine="python", comment="#").iloc[:, :6]
    t.columns = ["frame", "id", "x", "y", "w", "h"]
    return t.apply(pd.to_numeric, errors="coerce").dropna()

summary = []
for key in WANT:
    video = [p for p in glob.glob(f"{VID}/*{key}*.mp4")]
    truth = [p for p in glob.glob(f"{VID}/tracks_*{key}*.txt") if "behavior" not in p]
    if not video:
        print(f"\nno video found for {key}, skipping")
        continue
    video = video[0]
    cap = cv2.VideoCapture(video)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps, frames = cap.get(cv2.CAP_PROP_FPS) or 25, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first = cap.read()
    cap.release()
    cv2.imwrite(f"{OUT}/tracking/{key}_first_frame.jpg", first)
    print(f"\n=== {key}: {W}x{H}, {fps:.1f} fps, {frames} frames ({frames / fps / 60:.1f} min)")

    # 2. detect and track every frame
    model = YOLO(best[0])
    rows = []
    writer = cv2.VideoWriter(f"/tmp/{key}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i, r in enumerate(model.track(video, stream=True, persist=True, tracker="bytetrack.yaml",
                                      imgsz=SIZE, conf=CONF, device=0, verbose=False)):
        img = r.orig_img.copy()
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c, p in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(),
                                                   r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
                rows.append((i, tid, x1, y1, x2, y2, c, p))
                color = (255, 220, 0) if c == 1 else (255, 80, 0) if c == 0 else (0, 0, 255)
                cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(img, str(tid), (int(x1), int(y1) - 4), 0, 0.6, color, 2)
        writer.write(img)
        if i % 1000 == 0:
            print(f"  frame {i} of {frames}", flush=True)
    writer.release()
    det = pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2", "cls", "conf"])
    det.to_csv(f"{OUT}/tracking/{key}_detections.csv", index=False)

    # 3. one label per bee, by majority vote over its frames
    tracks = det.groupby("id").agg(first=("frame", "min"), last=("frame", "max"), seen=("frame", "size"),
                                   pollen_share=("cls", lambda c: (c == 1).mean()),
                                   y_start=("y2", "first"), y_end=("y2", "last"))
    tracks["label"] = det.groupby("id").cls.agg(lambda c: NAMES[Counter(c).most_common(1)[0][0]])
    tracks["moved_y"] = (tracks.y_end - tracks.y_start) / H
    tracks = tracks[tracks.seen >= 5]                 # drop flickers shorter than 5 frames
    tracks.to_csv(f"{OUT}/tracking/{key}_tracks.csv")
    counts = tracks.label.value_counts().to_dict()
    print(f"  tracked bees (5+ frames): {len(tracks)}  {counts}")
    print(f"  moved up >10% of frame: {(tracks.moved_y < -0.1).sum()}, down >10%: {(tracks.moved_y > 0.1).sum()}")

    # 4. compare with the dataset's own tracks, inside the zone they cover
    score = {}
    if truth:
        gt = read_tracks(truth[0])
        if gt[["x", "y", "w", "h"]].max().max() <= 1.5:
            gt[["x", "w"]] *= W
            gt[["y", "h"]] *= H
        print(f"  reference tracks: {gt.id.nunique()} bees over frames {int(gt.frame.min())}-{int(gt.frame.max())}")
        zx1, zy1 = gt.x.min(), gt.y.min()
        zx2, zy2 = (gt.x + gt.w).max(), (gt.y + gt.h).max()
        cx, cy = (det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2
        zone = det[(cx > zx1) & (cx < zx2) & (cy > zy1) & (cy < zy2)]

        def evaluate(offset):
            acc = mm.MOTAccumulator(auto_id=True)
            p_by, g_by = dict(list(zone.groupby("frame"))), dict(list(gt.groupby("frame")))
            for f in sorted(set(g_by) | set(k + offset for k in p_by)):
                g = g_by.get(f, gt.iloc[:0])
                p = p_by.get(f - offset, zone.iloc[:0])
                gb = g[["x", "y", "w", "h"]].values
                pb = np.c_[p.x1, p.y1, p.x2 - p.x1, p.y2 - p.y1] if len(p) else np.empty((0, 4))
                acc.update(g.id.values, p.id.values, overlap_cost(gb, pb))
            return mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches", "recall", "precision",
                                                             "num_unique_objects"], name=key)

        offset = max((-1, 0, 1), key=lambda o: evaluate(o)["idf1"].iloc[0])
        m = evaluate(offset).iloc[0]
        score = {k: round(float(v), 3) for k, v in m.items()}
        print(f"  frame offset {offset}: " + ", ".join(f"{k} {v}" for k, v in score.items()))
        cv2.rectangle(first, (int(zx1), int(zy1)), (int(zx2), int(zy2)), (0, 255, 255), 3)
        cv2.imwrite(f"{OUT}/tracking/{key}_first_frame.jpg", first)

    summary.append({"video": key, "frames": frames, "fps": round(fps, 1), "tracked_bees": len(tracks),
                    **{f"label_{k}": v for k, v in counts.items()}, **score})

    # 5. a smaller demo clip: the first 30 seconds at 960 px wide
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f"/tmp/{key}.mp4", "-t", "30", "-vf", "scale=960:-2",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", f"{OUT}/tracking/{key}_demo.mp4"], check=True)

pd.DataFrame(summary).to_csv(f"{OUT}/tracking/summary.csv", index=False)
print("\n" + pd.DataFrame(summary).to_string(index=False) + "\n\nDONE")
