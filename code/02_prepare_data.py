import hashlib, os, re, time, zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
import cv2, numpy as np, pandas as pd, requests
import matplotlib.pyplot as plt

URL = "https://zenodo.org/records/14929560/files/dataset.zip?download=1"
MD5 = "1750347f386c8c7bef7a5c8d53a2be72"
HEADERS = {"User-Agent": "pollen-foraging-tracker/2.0 (+https://github.com/rashmikanna/pollen-foraging-tracker-v2-IIIT-iHub-CV)"}
ZIP, OUT, WIDTH = "/tmp/dataset.zip", "/kaggle/working", 1280

# 1. download, picking up where it left off if the connection drops
have, total, fails, shown = (os.path.getsize(ZIP) if os.path.exists(ZIP) else 0), None, 0, 0
while total is None or have < total:
    try:
        with requests.get(URL, headers={**HEADERS, "Range": f"bytes={have}-"}, stream=True, timeout=60) as r:
            if r.status_code == 416:
                break
            r.raise_for_status()
            if r.status_code != 206:
                have = 0
            total = have + int(r.headers["Content-Length"])
            with open(ZIP, "ab" if have else "wb") as f:
                for chunk in r.iter_content(8 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    fails = 0
                    if have - shown > 1e9:
                        shown = have
                        print(f"{have / 1e9:.1f} of {total / 1e9:.1f} GB", flush=True)
    except requests.RequestException as e:
        fails += 1
        if fails > 15:
            raise
        have = os.path.getsize(ZIP) if os.path.exists(ZIP) else 0
        print("connection problem, retrying:", str(e)[:80], flush=True)
        time.sleep(min(60, 10 * fails))

md5 = hashlib.md5()
with open(ZIP, "rb") as f:
    while block := f.read(16 << 20):
        md5.update(block)
assert md5.hexdigest() == MD5, "download is damaged: delete /tmp/dataset.zip and run again"
print("download complete and verified")

# 2. work out the session from the file name
def session(stem):
    m = re.match(r"(\d{8})([a-z]+)", stem)
    if m:
        return f"{m[1]}_{m[2]}"
    m = re.match(r"bee_(\d{8})", stem)
    return f"bee_{m[1]}" if m else "other"

src = zipfile.ZipFile(ZIP)
names = [n for n in src.namelist() if "__MACOSX" not in n and not n.endswith("/")]
for n in names:
    if n.count("/") == 1 and n.endswith((".txt", ".yaml")):
        print(f"\n--- {n}\n{src.read(n)[:500].decode('utf-8', 'replace')}")

rows, texts = [], {}
for n in names:
    p = PurePosixPath(n)
    if p.suffix.lower() == ".jpg":
        part = "background" if "background" in n else p.parts[1]
        rows.append({"path": n, "stem": p.stem, "part": part, "session": session(p.stem)})
    elif p.suffix == ".txt" and len(p.parts) > 2:
        texts[("pollenbee" if "pollenbee" in n else "pollen", p.parts[1], p.stem)] = src.read(n).decode()
df = pd.DataFrame(rows)

def count(row, kind):
    t = texts.get((kind, row.part, row.stem), "")
    return Counter(int(float(l.split()[0])) for l in t.splitlines() if l.strip())

for kind in ("pollenbee", "pollen"):
    c = [count(r, kind) for r in df.itertuples()]
    for k in sorted({k for x in c for k in x}):
        df[f"{kind}_{k}"] = [x[k] for x in c]
df.to_csv(f"{OUT}/frames.csv", index=False)

# 3. shrink the images and pack everything into one zip
def shrink(data):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if w > WIDTH:
        img = cv2.resize(img, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()

with zipfile.ZipFile(f"{OUT}/bee_pollen_1280.zip", "w", zipfile.ZIP_STORED) as dst, ThreadPoolExecutor(4) as pool:
    for i in range(0, len(df), 64):
        batch = list(df.iloc[i:i + 64].itertuples())
        for r, data in zip(batch, pool.map(shrink, [src.read(r.path) for r in batch])):
            dst.writestr(f"{r.part}/images/{r.stem}.jpg", data)
        if i % 1920 == 0:
            print(f"{i} of {len(df)} images", flush=True)
    for (kind, part, stem), t in texts.items():
        dst.writestr(f"{part}/labels_{kind}/{stem}.txt", t)

# 4. one picture per session, so we can see which ones are the same hive
groups = list(df[df.part != "background"].groupby("session"))
cols = 4
fig, axes = plt.subplots(-(-len(groups) // cols), cols, figsize=(22, 3.6 * -(-len(groups) // cols)), squeeze=False)
for ax in axes.flat:
    ax.axis("off")
for ax, (name, g) in zip(axes.flat, groups):
    img = cv2.imdecode(np.frombuffer(src.read(g.path.iloc[len(g) // 2]), np.uint8), cv2.IMREAD_COLOR)
    ax.imshow(cv2.cvtColor(cv2.resize(img, (640, round(640 * img.shape[0] / img.shape[1]))), cv2.COLOR_BGR2RGB))
    ax.set_title(f"{name} ({len(g)})", fontsize=13)
plt.tight_layout()
plt.savefig(f"{OUT}/sessions.jpg", dpi=70)
plt.show()

table = df.groupby(["session", "part"]).size().unstack(fill_value=0)
table = table.join(df.groupby("session")[[c for c in df if c.startswith("pollen")]].sum())
print("\n" + table.to_string())
print("\nsize of the packed dataset:", round(os.path.getsize(f"{OUT}/bee_pollen_1280.zip") / 1e9, 2), "GB\nDONE")
