import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "motmetrics", "lap"], check=True)

import glob, os, shutil
from collections import Counter
import cv2, numpy as np, pandas as pd, motmetrics as mm
from ultralytics import YOLO
from ultralytics.utils import ROOT

OUT, VID = "/kaggle/working/counting", "/tmp/videos"
KEY, SIZE, CONF = "20230711b", 1024, 0.1
LINE = 0.33                      # counting line, as a fraction of frame height, just below the hive entrance
CLIP = 30                        # seconds used for the hand-count check
NAMES = {0: "bee", 1: "pollen-bee", 2: "drone", 3: "wasp"}
os.makedirs(OUT, exist_ok=True)
os.makedirs(VID, exist_ok=True)

for p in glob.glob("/kaggle/input/**/*.mp4", recursive=True) + glob.glob("/kaggle/input/**/tracks_*.txt", recursive=True):
    shutil.copy(p, VID)
video = glob.glob(f"{VID}/*{KEY}*.mp4")[0]
truth = [p for p in glob.glob(f"{VID}/tracks_*{KEY}*.txt") if "behavior" not in p][0]
best = glob.glob("/kaggle/input/**/unseen/weights/best.pt", recursive=True)[0]
cap = cv2.VideoCapture(video)
W, H, FPS = int(cap.get(3)), int(cap.get(4)), cap.get(5)
cap.release()
line_y = int(LINE * H)

# 1. tracker settings to compare: the default, and two that wait longer before dropping a lost bee
def tracker_file(name, base, **changes):
    text = open(ROOT / "cfg/trackers" / f"{base}.yaml").read()
    lines = [l for l in text.splitlines() if l.split(":")[0].strip() not in changes]
    lines += [f"{k}: {v}" for k, v in changes.items()]
    path = f"/tmp/{name}.yaml"
    open(path, "w").write("\n".join(lines))
    return path

TRACKERS = {
    "bytetrack_default": tracker_file("bytetrack_default", "bytetrack"),
    "bytetrack_patient": tracker_file("bytetrack_patient", "bytetrack", track_buffer=150, match_thresh=0.9),
    "botsort_patient": tracker_file("botsort_patient", "botsort", track_buffer=150, match_thresh=0.9, gmc_method="none"),
}

def run(tracker):
    rows = []
    model = YOLO(best)
    for i, r in enumerate(model.track(video, stream=True, persist=True, tracker=tracker, imgsz=SIZE,
                                      conf=CONF, device=0, verbose=False)):
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), tid, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.int().tolist(), r.boxes.cls.int().tolist()):
                rows.append((i, tid, x1, y1, x2, y2, c))
    return pd.DataFrame(rows, columns=["frame", "id", "x1", "y1", "x2", "y2", "cls"])

def overlap_cost(a, b):
    if not len(a) or not len(b):
        return np.empty((len(a), len(b)))
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    w = np.clip(np.minimum(a[..., 0] + a[..., 2], b[..., 0] + b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 1] + a[..., 3], b[..., 1] + b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    inter = w * h
    cost = 1 - inter / (a[..., 2] * a[..., 3] + b[..., 2] * b[..., 3] - inter)
    cost[cost > 0.5] = np.nan
    return cost

gt = pd.read_csv(truth, sep=r"[,\s]+", header=None, engine="python").iloc[:, :6]
gt.columns = ["frame", "id", "x", "y", "w", "h"]
gt = gt.apply(pd.to_numeric, errors="coerce").dropna()
if gt[["x", "y", "w", "h"]].max().max() <= 1.5:
    gt[["x", "w"]] *= W
    gt[["y", "h"]] *= H
zx1, zy1, zx2, zy2 = gt.x.min(), gt.y.min(), (gt.x + gt.w).max(), (gt.y + gt.h).max()

def score(det, offset=1):
    cx, cy = (det.x1 + det.x2) / 2, (det.y1 + det.y2) / 2
    zone = det[(cx > zx1) & (cx < zx2) & (cy > zy1) & (cy < zy2)]
    acc = mm.MOTAccumulator(auto_id=True)
    p_by, g_by = dict(list(zone.groupby("frame"))), dict(list(gt.groupby("frame")))
    for f in sorted(set(g_by) | set(k + offset for k in p_by)):
        g, p = g_by.get(f, gt.iloc[:0]), p_by.get(f - offset, zone.iloc[:0])
        pb = np.c_[p.x1, p.y1, p.x2 - p.x1, p.y2 - p.y1] if len(p) else np.empty((0, 4))
        acc.update(g.id.values, p.id.values, overlap_cost(g[["x", "y", "w", "h"]].values, pb))
    m = mm.metrics.create().compute(acc, metrics=["mota", "idf1", "num_switches", "recall", "precision"]).iloc[0]
    return {k: round(float(v), 3) for k, v in m.items()}

# 2. count bees whose centre crosses the line, once per track
def crossings(det):
    det = det.assign(cy=(det.y1 + det.y2) / 2).sort_values(["id", "frame"])
    label = det.groupby("id").cls.agg(lambda c: NAMES[Counter(c).most_common(1)[0][0]])
    events = []
    for tid, t in det.groupby("id"):
        below = (t.cy.values > line_y).astype(int)
        steps = np.diff(below)
        for kind, hit in (("in", -1), ("out", 1)):
            idx = np.where(steps == hit)[0]
            if len(idx):
                events.append((tid, kind, int(t.frame.values[idx[0] + 1]), label[tid]))
    return pd.DataFrame(events, columns=["id", "direction", "frame", "label"])

results, kept = [], {}
for name, tracker in TRACKERS.items():
    print(f"tracking with {name} ...", flush=True)
    det = run(tracker)
    ev = crossings(det)
    clip = ev[ev.frame < CLIP * FPS]
    row = {"tracker": name, "tracks": det.id.nunique(), **score(det),
           "in_total": int((ev.direction == "in").sum()),
           "in_pollen": int(((ev.direction == "in") & (ev.label == "pollen-bee")).sum()),
           f"in_first_{CLIP}s": int((clip.direction == "in").sum()),
           f"in_pollen_first_{CLIP}s": int(((clip.direction == "in") & (clip.label == "pollen-bee")).sum())}
    print("  " + ", ".join(f"{k} {v}" for k, v in row.items() if k != "tracker"), flush=True)
    results.append(row)
    kept[name] = (det, ev)
    det.to_csv(f"{OUT}/{name}_detections.csv", index=False)
    ev.to_csv(f"{OUT}/{name}_crossings.csv", index=False)

table = pd.DataFrame(results)
table.to_csv(f"{OUT}/tracker_comparison.csv", index=False)
top = table.sort_values("idf1", ascending=False).tracker.iloc[0]
print(f"\nbest tracker by IDF1: {top}")

# 3. two clips of the first 30 s: one with the line only (for counting by hand), one with the model's counts
det, ev = kept[top]
by_frame = dict(list(det.groupby("frame")))
cap = cv2.VideoCapture(video)
plain = cv2.VideoWriter("/tmp/plain.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
shown = cv2.VideoWriter("/tmp/shown.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
for f in range(int(CLIP * FPS)):
    ok, img = cap.read()
    if not ok:
        break
    cv2.line(img, (0, line_y), (W, line_y), (0, 255, 255), 2)
    plain.write(img)
    for r in by_frame.get(f, det.iloc[:0]).itertuples():
        color = (255, 220, 0) if r.cls == 1 else (255, 80, 0) if r.cls == 0 else (0, 0, 255)
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 2)
        cv2.putText(img, str(r.id), (int(r.x1), int(r.y1) - 4), 0, 0.6, color, 2)
    done = ev[(ev.frame <= f) & (ev.direction == "in")]
    text = f"arrived: {len(done)}   with pollen: {(done.label == 'pollen-bee').sum()}"
    cv2.rectangle(img, (0, H - 60), (720, H), (0, 0, 0), -1)
    cv2.putText(img, text, (15, H - 20), 0, 1.2, (255, 255, 255), 2)
    shown.write(img)
cap.release()
plain.release()
shown.release()
for src, dst in (("/tmp/plain.mp4", "hand_count_clip.mp4"), ("/tmp/shown.mp4", "model_count_clip.mp4")):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", "scale=1280:-2", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "24", f"{OUT}/{dst}"], check=True)

print("\n" + table.to_string(index=False) + "\n\nDONE")
