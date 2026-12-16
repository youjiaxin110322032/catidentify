"""
貓耳分類模型（ear / noear）本機訓練腳本
用 ear/、noear/ 兩個資料夾的圖片訓練 YOLO 影像分類模型（整張圖判斷，不畫框）。

用法：python yolo_cls.py
輸出：runs/cat_ear_cls/<RUN_NAME>/weights/best.pt
"""

import os
import random
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

CONFIG = {
    "CLASSES": ["ear", "noear"],          # 資料夾名稱即類別名稱
    "DATASET_DIR": ROOT / ".tmp" / "cls_dataset",
    "VAL_RATIO": 0.2,
    "SEED": 42,
    "MODEL_WEIGHTS": "yolo26s-cls.pt",
    "FALLBACK_WEIGHTS": "yolo11s-cls.pt",
    "EPOCHS": 60,
    "PATIENCE": 15,
    "IMGSZ": 224,
    "BATCH_SIZE": 32,
    "WORKERS": 0 if os.name == "nt" else 4,
    "PROJECT_OUTPUT": ROOT / "runs" / "cat_ear_cls",
    "RUN_NAME": "cls_v1",
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def build_split(config: dict) -> Path:
    """把 ear/、noear/ 依類別分層切成 train/val，複製到 .tmp/cls_dataset。"""
    out = config["DATASET_DIR"]
    if out.exists():
        shutil.rmtree(out)
    rng = random.Random(config["SEED"])

    for cls in config["CLASSES"]:
        files = sorted(p for p in (ROOT / cls).iterdir() if p.suffix.lower() in IMG_EXTS)
        if not files:
            raise FileNotFoundError(f"資料夾 {cls}/ 裡沒有圖片")
        rng.shuffle(files)
        n_val = max(1, round(len(files) * config["VAL_RATIO"]))
        for split, subset in (("val", files[:n_val]), ("train", files[n_val:])):
            dst = out / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for f in subset:
                shutil.copy2(f, dst / f.name)
        print(f"[資料集] {cls}: train {len(files) - n_val} / val {n_val}")
    return out


def pick_device() -> str:
    if torch.cuda.is_available():
        print(f"[硬體] GPU: {torch.cuda.get_device_name(0)}")
        return "0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    print("[硬體] 未偵測到 GPU，使用 CPU")
    return "cpu"


def load_model(config: dict) -> YOLO:
    try:
        return YOLO(config["MODEL_WEIGHTS"])
    except Exception as e:
        print(f"[提示] 無法載入 {config['MODEL_WEIGHTS']}（{e}），改用 {config['FALLBACK_WEIGHTS']}")
        return YOLO(config["FALLBACK_WEIGHTS"])


def main():
    data_dir = build_split(CONFIG)
    device = pick_device()
    model = load_model(CONFIG)

    model.train(
        data=str(data_dir),
        epochs=CONFIG["EPOCHS"],
        patience=CONFIG["PATIENCE"],
        imgsz=CONFIG["IMGSZ"],
        batch=CONFIG["BATCH_SIZE"],
        device=device,
        workers=CONFIG["WORKERS"],
        project=str(CONFIG["PROJECT_OUTPUT"]),
        name=CONFIG["RUN_NAME"],
        exist_ok=True,
        seed=CONFIG["SEED"],
        fliplr=0.5,
        flipud=0.0,
        degrees=15.0,
        hsv_s=0.4,
        hsv_v=0.4,
    )

    best = Path(model.trainer.best)
    print(f"\n[完成] 最佳權重：{best}")

    metrics = YOLO(best).val(data=str(data_dir), split="val", device=device)
    print(f"Top-1 準確率：{metrics.top1:.4f}")


if __name__ == "__main__":
    main()
