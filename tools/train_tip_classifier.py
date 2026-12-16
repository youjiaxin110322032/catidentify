"""
訓練「耳朵缺角（tipped，已結紮）/ 完整（intact，未結紮）」分類器。

輸入：
  .tmp/det_dataset/     由 tools/autolabel_ears.py 產生的左右耳框（用來裁耳朵）
  labels/ear_tip_labels.csv  每個耳朵小圖的人工標註（crop, label）
    crop 命名：<det 圖檔名>__L.jpg / __R.jpg（L = 畫面左耳，R = 畫面右耳）

輸出：
  .tmp/tip_cls/{train,val}/{intact,tipped}/   裁好的耳朵小圖（依 det_dataset 的 train/valid 切分，避免同一張圖洩漏）
  runs/cat_ear/tip_cls/weights/best.pt

用法：python tools/train_tip_classifier.py
     （要用合成剪耳樣本時，先跑一次本腳本建立 .tmp/tip_cls，再跑 tools/synth_tipped.py，最後再跑本腳本）
"""

import csv
import shutil
from pathlib import Path

import torch
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DET = ROOT / ".tmp" / "det_dataset"
LABELS = ROOT / "labels" / "ear_tip_labels.csv"
OUT = ROOT / ".tmp" / "tip_cls"
TIPPED_OVERSAMPLE = 3
IMGSZ = 320          # 耳尖是細節，用較高解析度
SYNTH = ROOT / ".tmp" / "synth"     # tools/synth_tipped.py 產生的合成樣本（只加入訓練集）
EXTRA = ROOT / "labels" / "extra"   # 額外的困難樣本：labels/extra/{tipped,intact}/*.jpg（只加入訓練集）


def build_dataset():
    labels = {}
    with open(LABELS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            labels[row["crop"]] = row["label"]

    if OUT.exists():
        shutil.rmtree(OUT)
    counts = {}
    for split, dst_split in (("train", "train"), ("valid", "val")):
        for lab in sorted((DET / split / "labels").glob("*.txt")):
            img = None
            for line in lab.read_text().splitlines():
                if not line.strip():
                    continue
                c, cx, cy, bw, bh = map(float, line.split())
                name = f"{lab.stem}__{'L' if int(c) == 0 else 'R'}.jpg"
                cls = labels.get(name)
                if cls is None:
                    continue   # 未標註或人工排除
                if img is None:
                    img = Image.open(DET / split / "images" / f"{lab.stem}.jpg").convert("RGB")
                w, h = img.size
                box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
                d = OUT / dst_split / cls
                d.mkdir(parents=True, exist_ok=True)
                crop = img.crop(box)
                # 缺角樣本約只有完整的 1/3：訓練集複製 3 份平衡兩類（驗證集不複製）
                reps = TIPPED_OVERSAMPLE if (cls == "tipped" and dst_split == "train") else 1
                for k in range(reps):
                    crop.save(d / (name if k == 0 else name.replace(".jpg", f"__dup{k}.jpg")), quality=95)
                counts[(dst_split, cls)] = counts.get((dst_split, cls), 0) + reps
    for cls in ("tipped", "intact"):
        src = EXTRA / cls
        if not src.exists():
            continue
        d = OUT / "train" / cls
        d.mkdir(parents=True, exist_ok=True)
        reps = TIPPED_OVERSAMPLE if cls == "tipped" else 1
        for f in sorted(src.glob("*.jpg")) + sorted(src.glob("*.png")):
            im = Image.open(f).convert("RGB")
            for k in range(reps):
                im.save(d / f"extra_{f.stem}__dup{k}.jpg", quality=95)
            counts[("train", cls)] = counts.get(("train", cls), 0) + reps
    # 合成剪耳 + 對照組（由 tools/synth_tipped.py 產生，只從訓練集完整耳合成）
    for cls in ("tipped", "intact"):
        src = SYNTH / cls
        if not src.exists():
            continue
        d = OUT / "train" / cls
        d.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.jpg")):
            shutil.copy2(f, d / f"synth_{f.name}")
            counts[("train", cls)] = counts.get(("train", cls), 0) + 1
    for k in sorted(counts):
        print(f"[資料集] {k[0]:5s} {k[1]:7s}: {counts[k]}")


def main():
    build_dataset()
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO("yolo26s-cls.pt")
    model.train(
        data=str(OUT),
        epochs=80,
        patience=20,
        imgsz=IMGSZ,
        scale=0.05,          # 預設 0.5 會隨機裁掉一半面積、常把耳尖切掉，等於教模型「平耳尖 = 完整」
        batch=32,
        device=device,
        workers=0,
        project=str(ROOT / "runs" / "cat_ear"),
        name="tip_cls",
        exist_ok=True,
        seed=42,
        fliplr=0.5,          # 單一耳朵小圖，左右翻轉不影響「缺角」判斷
        degrees=15.0,
        hsv_s=0.4,
        hsv_v=0.4,
        erasing=0.0,         # 關閉隨機擦除，避免把耳尖擦掉造成假的「缺角」
    )
    print(f"\n[完成] 最佳權重：{model.trainer.best}")


if __name__ == "__main__":
    main()
