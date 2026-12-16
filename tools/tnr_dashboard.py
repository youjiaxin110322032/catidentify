"""
貓咪結紮（TNR 剪耳）辨識儀表板 —— 本機網頁伺服器。

用法：
  python tools/tnr_dashboard.py              # 開啟 http://127.0.0.1:8000
  python tools/tnr_dashboard.py --port 8080  # 換埠號
  python tools/tnr_dashboard.py --host 0.0.0.0  # 讓同網段手機也能連（自行評估安全性）

功能：上傳 / 拖放 / 貼上貓咪照片，或開啟鏡頭即時辨識；
辨識流程沿用 tools/tnr_status.py（YOLO 左右耳偵測 + 缺角分類器）。
"""

import argparse
import base64
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import tnr_status

HERE = Path(__file__).resolve().parent
PAGE = HERE / "dashboard" / "index.html"
MAX_SIDE = 1600   # 過大的照片先縮小，避免推論變慢

app = FastAPI(title="Cat TNR dashboard")
_det = None
_lock = threading.Lock()   # 門檻是存在偵測器上的，同時間只讓一個請求推論


class DetectRequest(BaseModel):
    image: str = Field(..., description="data URL 或純 base64 的圖片")
    ear_conf: float = Field(0.35, ge=0.05, le=0.95)
    tip_threshold: float = Field(tnr_status.TIP_THRESHOLD, ge=0.05, le=0.95)
    annotate: bool = True


def get_detector():
    global _det
    if _det is None:
        device = "0" if torch.cuda.is_available() else "cpu"
        _det = tnr_status.TNRDetector(device=device)
        _det.detect(np.zeros((320, 320, 3), np.uint8))   # 暖機，第一次請求才不會卡
    return _det


def decode_image(data: str) -> np.ndarray:
    if "," in data[:100]:
        data = data.split(",", 1)[1]
    try:
        buf = np.frombuffer(base64.b64decode(data), np.uint8)
    except Exception:
        raise HTTPException(400, "圖片 base64 格式錯誤")
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "無法讀取圖片（支援 jpg / png / webp / bmp）")
    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img


def overall_status(cats):
    # 只要任一隻耳朵判斷到缺角，就報「已結紮」
    statuses = {c["status"] for c in cats}
    if not cats:
        return "未偵測到貓耳"
    if "已結紮" in statuses:
        return "已結紮"
    if statuses == {"未結紮"}:
        return "未結紮"
    return "無法確認"


@app.get("/")
def index():
    return FileResponse(PAGE)


@app.get("/api/health")
def health():
    det = get_detector()
    return {"ok": True, "device": "GPU" if det.device == "0" else "CPU",
            "default_tip_threshold": tnr_status.TIP_THRESHOLD}


@app.post("/api/detect")
def detect(req: DetectRequest):
    img = decode_image(req.image)
    det = get_detector()
    t0 = time.perf_counter()
    with _lock:
        det.ear_conf, det.tip_threshold = req.ear_conf, req.tip_threshold
        cats = det.detect(img)
    ms = (time.perf_counter() - t0) * 1000

    out = {
        "status": overall_status(cats),
        "ms": round(ms, 1),
        "width": img.shape[1],
        "height": img.shape[0],
        "cats": [{
            "status": c["status"],
            "box": [round(float(v), 1) for v in c["box"]],
            "ears": [{"name": e["name"], "conf": round(e["conf"], 3),
                      "tip_prob": round(e["tip_prob"], 3), "tipped": bool(e["tipped"]),
                      "too_small": bool(e["too_small"]),
                      "box": [round(v, 1) for v in e["box"]]} for e in c["ears"]],
        } for c in cats],
    }
    if req.annotate:
        vis = tnr_status.draw(img, cats)
        ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        out["annotated"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print("[載入模型] ...")
    det = get_detector()
    print(f"[就緒] 裝置：{'GPU' if det.device == '0' else 'CPU'}，打開 http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
