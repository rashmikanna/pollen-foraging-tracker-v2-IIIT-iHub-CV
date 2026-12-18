import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)

import glob, json, os, random, shutil, time, zipfile
import pandas as pd, torch

OUT, DS = "/kaggle/working", "/tmp/ds"
EPOCHS, SIZE, BATCH, MODEL = 30, 1024, 8, "yolo26s.pt"
NAMES = {0: "bee", 1: "pollen-bee", 2: "drone", 3: "wasp"}

# Hives the "unseen" model never trains on. 0609_c and 0711_b share the same ramp, so they stay together.
HELD_OUT = ["bee_20180814", "20230609_c", "20230711_b"]

gpus = torch.cuda.device_count()
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(gpus)])
assert gpus, "Turn on the accelerator: GPU T4 x2"

# 1. load the packed data
csv = glob.glob("/kaggle/input/**/frames.csv", recursive=True)
assert csv, "Add the output of 02_prepare_data with Add Input"
df = pd.read_csv(csv[0])
root = os.path.dirname(csv[0])
packed = glob.glob(f"{root}/**/bee_pollen_1280.zip", recursive=True)
packed = [p for p in packed if os.path.isfile(p)]
if packed:
    zipfile.ZipFile(packed[0]).extractall(DS)
else:
    found = glob.glob(f"{root}/**/train/labels_pollenbee", recursive=True)
    shutil.copytree(os.path.dirname(os.path.dirname(found[0])), DS, dirs_exist_ok=True)
for part in ("train", "val"):
    if not os.path.exists(f"{DS}/{part}/labels"):
        os.rename(f"{DS}/{part}/labels_pollenbee", f"{DS}/{part}/labels")
df["file"] = DS + "/" + df.part + "/images/" + df.stem + ".jpg"
print("frames ready:", df.file.map(os.path.exists).sum(), "of", len(df))

# 2. two training sets of the same size, one shared test set
held = df.session.isin(HELD_OUT)
train, val = df[df.part == "train"], df[df.part == "val"]
empty = df[(df.part == "background") & ~held]
unseen = train[~train.session.isin(HELD_OUT)]
need = unseen.pollenbee_1.value_counts()
seen = pd.concat([g.sample(need.get(k, 0), random_state=0) for k, g in train.groupby("pollenbee_1")])
test = val[val.session.isin(HELD_OUT)]
check = val[~val.session.isin(HELD_OUT)]        # only used to pick the best epoch
assert not set(unseen.session) & set(test.session)
assert not set(seen.stem) & set(test.stem)

os.makedirs(f"{OUT}/splits", exist_ok=True)
def save_list(name, frames):
    path = f"{OUT}/splits/{name}.txt"
    open(path, "w").write("\n".join(frames.file))
    print(f"{name:13} {len(frames):5} frames, {int(frames.pollenbee_1.sum()):5} pollen bees")
    return path

lists = {"unseen": save_list("train_unseen", pd.concat([unseen, empty])),
         "seen": save_list("train_seen", pd.concat([seen, empty])),
         "check": save_list("check", check), "test": save_list("test", test)}
for s in HELD_OUT:
    lists[s] = save_list(f"test_{s}", test[test.session == s])

def data_file(name, train_list, test_list):
    path = f"/tmp/{name}.yaml"
    json.dump({"path": DS, "train": train_list, "val": lists["check"], "test": test_list, "names": NAMES}, open(path, "w"))
    return path

# 3. train both models at the same time, one on each GPU
code = """
import sys
from ultralytics import YOLO
name, data, gpu, model, epochs, size, batch, out = sys.argv[1:]
YOLO(model).train(data=data, device=gpu, epochs=int(epochs), imgsz=int(size), batch=int(batch), workers=2,
                  seed=1, project=out + "/runs", name=name, exist_ok=True, verbose=False)
"""
open("/tmp/train.py", "w").write(code)
from ultralytics import YOLO
YOLO(MODEL)                                      # download the starting weights once

def start(name, gpu):
    args = [name, data_file(name, lists[name], lists["test"]), gpu, MODEL, EPOCHS, SIZE, BATCH, OUT]
    return subprocess.Popen([sys.executable, "/tmp/train.py", *map(str, args)],
                            stdout=open(f"{OUT}/{name}.log", "w"), stderr=subprocess.STDOUT)

def wait(jobs):
    last, begun = {}, time.time()
    while any(j.poll() is None for j in jobs.values()):
        time.sleep(20)
        for name in jobs:
            f = f"{OUT}/runs/{name}/results.csv"
            n = len(open(f).readlines()) - 1 if os.path.exists(f) else 0
            if n != last.get(name, 0):
                last[name] = n
                print(f"{name}: epoch {n} of {EPOCHS}, {(time.time() - begun) / 60:.0f} min", flush=True)
    for name, j in jobs.items():
        if j.returncode:
            print(f"\n{name} FAILED\n" + open(f"{OUT}/{name}.log").read()[-3000:])

if gpus > 1:
    first = start("unseen", 0)
    time.sleep(120)                              # let it finish reading the labels first
    wait({"unseen": first, "seen": start("seen", 1)})
else:
    for name in ("unseen", "seen"):
        wait({name: start(name, 0)})

# 4. score both models on the same test frames
rows = []
for name in ("unseen", "seen"):
    best = f"{OUT}/runs/{name}/weights/best.pt"
    if not os.path.exists(best):
        continue
    model = YOLO(best)
    for where in ["test", *HELD_OUT, "check"]:
        m = model.val(data=data_file("score", lists[name], lists[where]), split="test", imgsz=SIZE, batch=BATCH,
                      device=0, workers=2, plots=where == "test", project=f"{OUT}/runs", name=f"{name}_{where}",
                      exist_ok=True, verbose=False)
        for i, c in enumerate(m.box.ap_class_index):
            rows.append({"model": name, "tested_on": where, "class": NAMES[int(c)], "AP50": m.box.ap50[i],
                         "AP50-95": m.box.ap[i], "precision": m.box.p[i], "recall": m.box.r[i]})
    if name == "unseen":
        busy = test.sort_values("pollenbee_1", ascending=False).groupby("session").head(4)
        model.predict(list(busy.file), imgsz=SIZE, conf=0.25, device=0, save=True, line_width=2,
                      project=f"{OUT}/runs", name="examples", exist_ok=True, verbose=False)

results = pd.DataFrame(rows).round(3)
results.to_csv(f"{OUT}/results.csv", index=False)
print("\n" + results[results["class"].isin(["bee", "pollen-bee"])].to_string(index=False))
print("\nDONE")
