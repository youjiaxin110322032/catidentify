"""
用 CatFLW 48 點特徵點自動產生「左耳 / 右耳」YOLO 偵測標註。

類別（以畫面位置區分，不是貓的解剖左右）：
  0 left_ear  ：畫面左側的耳朵
  1 right_ear ：畫面右側的耳朵

耳朵特徵點索引（CatFLW 48 點）：
  22-26 一隻耳朵（24 為耳尖），27-31 另一隻耳朵（29 為耳尖）

用法：
  python tools/autolabel_ears.py                 # 讀 ear/ noear/，輸出 .tmp/det_dataset
  python tools/autolabel_ears.py --src ear noear --out .tmp/det_dataset --val 0.2

輸出：
  <out>/train|valid/images|labels、<out>/data.yaml
  <out>/rejected.txt   ：被品質規則剔除的圖片與原因
  <out>/preview_*.jpg  ：畫好框的縮圖拼貼，供人工檢查
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catflw_landmarks import CatLandmarker  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EAR_A = [22, 23, 24, 25, 26]   # 24 = 耳尖
EAR_B = [27, 28, 29, 30, 31]   # 29 = 耳尖
TIP_A, TIP_B = 24, 29
CLASS_NAMES = ["left_ear", "right_ear"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

PAD_X = 0.15     # 左右各外擴耳框寬度的比例（耳毛常超出特徵點）
PAD_TOP = 0.12   # 往上外擴耳框高度的比例（耳尖毛）
PAD_BOTTOM = 0.05


def ear_box(pts: np.ndarray, w: int, h: int):
    x1, y1 = pts.min(0)
    x2, y2 = pts.max(0)
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - bw * PAD_X, x2 + bw * PAD_X
    y1, y2 = y1 - bh * PAD_TOP, y2 + bh * PAD_BOTTOM
    return [float(np.clip(x1, 0, w)), float(np.clip(y1, 0, h)),
            float(np.clip(x2, 0, w)), float(np.clip(y2, 0, h))]


def check_quality(face, pts, w, h):
    """回傳 None 表示通過，否則回傳剔除原因。"""
    fx1, fy1, fx2, fy2 = face
    fw, fh = fx2 - fx1, fy2 - fy1
    if fw < 40 or fh < 40:
        return f"臉太小或未偵測到 ({fw:.0f}x{fh:.0f})"
    for ids, tip in ((EAR_A, TIP_A), (EAR_B, TIP_B)):
        e = pts[ids]
        ew, eh = np.ptp(e[:, 0]), np.ptp(e[:, 1])
        if eh < 0.12 * fh or ew < 0.08 * fw:
            return "耳朵特徵點過於集中（可能未朝向鏡頭）"
        if ew > 0.9 * fw or eh > 0.9 * fh:
            return "耳框過大（特徵點不合理）"
        base_y = e[[0, -1], 1].mean()
        if pts[tip, 1] > base_y:
            return "耳尖低於耳根（倒轉或特徵點錯誤）"
    ca, cb = pts[EAR_A].mean(0), pts[EAR_B].mean(0)
    if np.hypot(*(ca - cb)) < 0.3 * fw:
        return "兩耳距離過近（側臉或重疊）"
    return None


def to_yolo(box, w, h):
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", nargs="+", default=["ear", "noear"])
    ap.add_argument("--out", default=".tmp/det_dataset")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = (ROOT / args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "valid"):
        for sub in ("images", "labels"):
            (out / split / sub).mkdir(parents=True)

    files = []
    for d in args.src:
        files += sorted(p for p in (ROOT / d).iterdir() if p.suffix.lower() in IMG_EXTS)
    rng = random.Random(args.seed)
    rng.shuffle(files)

    lm = CatLandmarker()
    accepted, rejected, previews = [], [], []
    for i, f in enumerate(files, 1):
        try:
            img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        except Exception as e:
            rejected.append((f, f"無法讀取：{e}"))
            continue
        w, h = img.size
        face, _, pts = lm.detect(img)
        reason = check_quality(face, pts, w, h)
        if reason:
            rejected.append((f, reason))
            continue

        boxes = [ear_box(pts[EAR_A], w, h), ear_box(pts[EAR_B], w, h)]
        boxes.sort(key=lambda b: (b[0] + b[2]) / 2)   # 畫面左側 = left_ear
        accepted.append((f, img, boxes))
        if i % 25 == 0:
            print(f"  已處理 {i}/{len(files)}")

    n_val = max(1, round(len(accepted) * args.val))
    for k, (f, img, boxes) in enumerate(accepted):
        split = "valid" if k < n_val else "train"
        stem = f"{f.parent.name}_{f.stem}"
        img.save(out / split / "images" / f"{stem}.jpg", quality=95)
        w, h = img.size
        lines = [f"{c} " + " ".join(f"{v:.6f}" for v in to_yolo(b, w, h)) for c, b in enumerate(boxes)]
        (out / split / "labels" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        previews.append((stem, img, boxes))

    data = {"path": str(out), "train": "train/images", "val": "valid/images",
            "nc": len(CLASS_NAMES), "names": CLASS_NAMES}
    (out / "data.yaml").write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    (out / "rejected.txt").write_text(
        "\n".join(f"{p.relative_to(ROOT)}\t{r}" for p, r in rejected) + "\n", encoding="utf-8")

    # 預覽拼貼：每張 30 格
    colors = ["#00e5ff", "#ff3d9a"]
    tile = 260
    for page in range(0, len(previews), 30):
        chunk = previews[page:page + 30]
        sheet = Image.new("RGB", (tile * 6, tile * ((len(chunk) + 5) // 6)), "black")
        for j, (stem, img, boxes) in enumerate(chunk):
            t = img.copy()
            d = ImageDraw.Draw(t)
            lw = max(2, int(max(t.size) / 150))
            for c, b in enumerate(boxes):
                d.rectangle(b, outline=colors[c], width=lw)
            t.thumbnail((tile, tile))
            dd = ImageDraw.Draw(t)
            dd.text((3, 3), stem[:28], fill="yellow", stroke_width=2, stroke_fill="black")
            sheet.paste(t, ((j % 6) * tile, (j // 6) * tile))
        sheet.save(out / f"preview_{page // 30:02d}.jpg", quality=85)

    print(f"\n完成：通過 {len(accepted)} 張（train {len(accepted) - n_val} / valid {n_val}），剔除 {len(rejected)} 張")
    print(f"資料集：{out / 'data.yaml'}")
    print(f"剔除清單：{out / 'rejected.txt'}")


if __name__ == "__main__":
    main()
