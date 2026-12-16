"""
合成剪耳（缺角）訓練樣本：從「完整耳朵」小圖切出耳朵遮罩（SAM2），人工剪掉耳尖或剪出 V 形缺口，
剪掉的部分用推估的背景補上。用來補足真實剪耳樣本太少、缺少背面視角 / V 形缺口的問題。

為避免分類器把「修補痕跡」當成剪耳線索，每張完整耳朵也會產生一張「在背景處做同樣修補」的對照圖（仍標 intact）。

只使用 .tmp/tip_cls/train/intact（訓練集）當來源，驗證集維持純真實照片。

輸出：.tmp/synth/{tipped,intact}/*.jpg
用法：python tools/synth_tipped.py [--per-image 2]
"""

import argparse
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ear_shape import EarShape  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / ".tmp" / "tip_cls" / "train" / "intact"
OUT = ROOT / ".tmp" / "synth"


def background_fill(img, mask):
    """把耳朵（遮罩稍微外擴）挖掉後 inpaint，得到「耳朵後面的背景」推估圖。"""
    k = max(7, int(0.08 * min(mask.shape)) | 1)
    big = cv2.dilate(mask, np.ones((k, k), np.uint8))
    return cv2.inpaint(img, big * 255, 7, cv2.INPAINT_TELEA)


def ear_axis(mask):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    top = pts[ys <= ys.min() + max(2, 0.03 * (ys.max() - ys.min()))]
    apex = top.mean(0)
    base = pts[ys >= ys.min() + 0.6 * (ys.max() - ys.min())].mean(0)
    axis = apex - base
    L = np.linalg.norm(axis)
    return apex, axis / (L + 1e-6), L


def cut_flat(mask, rng):
    """垂直耳朵軸線（±25 度）平剪掉耳尖 12%~28%。"""
    apex, axis, L = ear_axis(mask)
    ang = np.deg2rad(rng.uniform(-25, 25))
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    n = rot @ axis
    d = rng.uniform(0.12, 0.28) * L
    ys, xs = np.nonzero(mask)
    proj = (np.stack([xs, ys], 1) - apex) @ n          # 越接近耳尖越大（≈0）
    cut = np.zeros_like(mask)
    sel = proj > -d
    cut[ys[sel], xs[sel]] = 1
    return cut


def cut_notch(mask, rng):
    """在耳朵上半部的邊緣剪一個 V 形缺口。"""
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)
    ys = np.nonzero(mask)[0]
    y0, y1 = ys.min(), ys.max()
    H = y1 - y0
    cand = c[(c[:, 1] < y0 + 0.45 * H) & (c[:, 1] > y0 + 0.03 * H)]
    if len(cand) == 0:
        return None
    p = cand[rng.integers(len(cand))].astype(float)
    M = cv2.moments(mask)
    cen = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
    inward = (cen - p) / (np.linalg.norm(cen - p) + 1e-6)
    side = np.array([-inward[1], inward[0]])
    depth = rng.uniform(0.10, 0.22) * H
    half = rng.uniform(0.05, 0.12) * H
    tri = np.array([p - inward * 0.2 * depth + side * half,
                    p - inward * 0.2 * depth - side * half,
                    p + inward * depth]).astype(np.int32)
    cut = np.zeros_like(mask)
    cv2.fillPoly(cut, [tri], 1)
    return cut & mask


def random_bg_blob(mask, like, rng):
    """在背景（耳朵外）放一塊與剪口面積相近的區域，做對照修補。"""
    h, w = mask.shape
    area = max(30, int(like.sum()))
    r = int(max(3, np.sqrt(area / np.pi)))
    bg = np.argwhere(cv2.dilate(mask, np.ones((9, 9), np.uint8)) == 0)
    if len(bg) == 0:
        return None
    y, x = bg[rng.integers(len(bg))]
    blob = np.zeros_like(mask)
    cv2.circle(blob, (int(x), int(y)), r, 1, -1)
    return blob & (1 - mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-image", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "tipped").mkdir(parents=True)
    (OUT / "intact").mkdir(parents=True)

    es = EarShape(device="0")
    files = sorted(f for f in SRC.glob("*.jpg") if "__dup" not in f.name)
    n_t = n_i = 0
    for i, f in enumerate(files):
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        if min(h, w) < 48:
            continue
        box = [w * 0.15 / 1.3, h * 0.12 / 1.17, w * (1 - 0.15 / 1.3), h * (1 - 0.05 / 1.17)]
        mask = es.segment(img, box)
        if mask is None or mask.sum() < 0.08 * h * w:
            continue
        bg = background_fill(img, mask)
        for k in range(args.per_image):
            cut = cut_flat(mask, rng) if rng.random() < 0.5 else cut_notch(mask, rng)
            if cut is None or cut.sum() < 20:
                continue
            # SAM 遮罩不含耳緣最外圈細毛：把剪口外圍一圈也換成背景，避免留下原本耳緣的「鬼影」
            kk = max(5, int(0.05 * min(h, w)) | 1)
            remaining = mask & (1 - cut)
            cut = cv2.dilate(cut, np.ones((kk, kk), np.uint8)) & (1 - cv2.erode(remaining, np.ones((3, 3), np.uint8)))
            soft = cv2.GaussianBlur(cut.astype(np.float32), (3, 3), 0)[..., None]
            out = (img * (1 - soft) + bg * soft).astype(np.uint8)
            cv2.imwrite(str(OUT / "tipped" / f"{f.stem}__syn{k}.jpg"), out, [cv2.IMWRITE_JPEG_QUALITY, 92])
            n_t += 1
            blob = random_bg_blob(mask, cut, rng)
            if blob is not None and blob.sum() > 0:
                bg2 = cv2.inpaint(img, cv2.dilate(blob, np.ones((5, 5), np.uint8)) * 255, 7, cv2.INPAINT_TELEA)
                sb = cv2.GaussianBlur(blob.astype(np.float32), (3, 3), 0)[..., None]
                out2 = (img * (1 - sb) + bg2 * sb).astype(np.uint8)
                cv2.imwrite(str(OUT / "intact" / f"{f.stem}__ctl{k}.jpg"), out2, [cv2.IMWRITE_JPEG_QUALITY, 92])
                n_i += 1
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}")
    print(f"[完成] 合成剪耳 {n_t} 張、對照完整耳 {n_i} 張 -> {OUT}")


if __name__ == "__main__":
    main()
