"""
用電腦鏡頭即時偵測貓耳，並判斷是否已結紮（TNR 剪耳）。

用法：
  python tools/webcam_detect.py                 # 預設鏡頭 0，結紮判斷模式
  python tools/webcam_detect.py --cam 1         # 外接鏡頭
  python tools/webcam_detect.py --conf 0.5      # 調高耳朵偵測門檻減少誤判

模式（按 m 切換）：
  tnr     ：缺角耳朵畫紅框標「缺角」，完整耳朵畫綠框；整隻貓顯示「已結紮 / 未結紮 / 無法確認」
  contour ：YOLO 找耳朵 -> CatFLW 特徵點描出耳朵輪廓
  box     ：只顯示 YOLO 左右耳方框

操作：q 或 Esc 離開，m 切換模式，s 存下目前畫面到 runs/cat_ear/webcam_snapshots/
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import torch

import ear_refine
import tnr_status

ROOT = Path(__file__).resolve().parent.parent
MODES = ["tnr", "contour", "box"]


def open_camera(index: int):
    # Windows 用 DirectShow 開鏡頭較快、較穩定
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟鏡頭 {index}，請確認鏡頭未被其他程式佔用，或改用 --cam 1")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.35, help="耳朵偵測信心門檻")
    ap.add_argument("--tip-threshold", type=float, default=tnr_status.TIP_THRESHOLD, help="判定缺角的機率門檻")
    ap.add_argument("--mode", choices=MODES, default="tnr")
    ap.add_argument("--frames", type=int, default=0, help="只跑 N 幀後結束（測試用，0 = 不限）")
    ap.add_argument("--no-show", action="store_true", help="不開視窗（測試用）")
    args = ap.parse_args()

    device = "0" if torch.cuda.is_available() else "cpu"
    det = tnr_status.TNRDetector(device=device, ear_conf=args.conf, tip_threshold=args.tip_threshold)
    refiner = None   # 輪廓模式第一次用到時才載入特徵點模型
    mode = args.mode
    cap = open_camera(args.cam)
    snap_dir = ROOT / "runs" / "cat_ear" / "webcam_snapshots"
    win = "Cat TNR ear check (q: quit, m: mode, s: snapshot)"
    print(f"[鏡頭] 已開啟鏡頭 {args.cam}，裝置：{'GPU' if device == '0' else 'CPU'}")

    n, fps, t_prev = 0, 0.0, time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[警告] 讀不到鏡頭畫面")
                break

            t_now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(t_now - t_prev, 1e-6)) if n else 0.0
            t_prev = t_now
            header = f"FPS {fps:.1f}  mode: {mode} (m)"

            if mode == "tnr":
                cats = det.detect(frame)
                vis = tnr_status.draw(frame, cats, header=header)
                summary = ", ".join(c["status"] for c in cats) or "未偵測到貓耳"
            else:
                r = det.ear_model.predict(frame, conf=args.conf, device=device, verbose=False)[0]
                if mode == "contour":
                    refiner = refiner or ear_refine.EarRefiner()
                    dets = [(r.names[int(c)], float(p), b.tolist())
                            for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
                    vis = ear_refine.draw(frame, refiner.refine(frame, dets))
                else:
                    vis = r.plot(line_width=3)
                cv2.putText(vis, header, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                summary = f"{len(r.boxes)} 隻耳朵"

            n += 1
            if args.no_show:
                if n == 1 or n % 30 == 0:
                    print(f"  幀 {n}: {summary}  (FPS {fps:.1f})")
            else:
                cv2.imshow(win, vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("m"):
                    mode = MODES[(MODES.index(mode) + 1) % len(MODES)]
                if key == ord("s"):
                    snap_dir.mkdir(parents=True, exist_ok=True)
                    p = snap_dir / f"snap_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imencode(".jpg", vis)[1].tofile(str(p))
                    print(f"[截圖] {p}")
                if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    break
            if args.frames and n >= args.frames:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print(f"[結束] 共處理 {n} 幀，平均 FPS 約 {fps:.1f}")


if __name__ == "__main__":
    main()
