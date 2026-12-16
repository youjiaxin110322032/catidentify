"""
兩段式耳朵精準定位：
  1. YOLO（left_ear / right_ear）先找出耳朵大概位置，同時確認畫面中有貓。
  2. 在耳朵附近裁出臉部區域，跑 CatFLW 48 點特徵點，用耳朵輪廓點（22-26、27-31）
     畫出耳朵實際形狀，並由輪廓點算出緊貼的框。
特徵點結果與 YOLO 框對不上時，退回只用 YOLO 框。
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from catflw_landmarks import CatLandmarker  # noqa: E402

EAR_A = [22, 23, 24, 25, 26]
EAR_B = [27, 28, 29, 30, 31]
COLORS = {"left_ear": (255, 80, 0), "right_ear": (255, 220, 0)}   # BGR


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


class EarRefiner:
    def __init__(self, pad: float = 0.04, min_iou: float = 0.25):
        self.lm = CatLandmarker()
        self.pad = pad            # 緊貼框只外擴 4%（耳尖細毛）
        self.min_iou = min_iou    # 特徵點耳框與 YOLO 框至少要這麼重疊才採用

    def refine(self, frame_bgr: np.ndarray, dets: list):
        """
        dets: [(name, conf, [x1,y1,x2,y2]), ...]  YOLO 偵測結果
        回傳: [(name, conf, tight_box, polygon 或 None), ...]
        """
        if not dets:
            return []
        h, w = frame_bgr.shape[:2]
        boxes = np.array([d[2] for d in dets], dtype=float)
        ux1, uy1 = boxes[:, 0].min(), boxes[:, 1].min()
        ux2, uy2 = boxes[:, 2].max(), boxes[:, 3].max()
        uw, uh = ux2 - ux1, uy2 - uy1
        # 只偵測到一隻耳朵時，臉的寬度大約是耳框寬的 3 倍
        side = uw * (0.4 if len(dets) > 1 else 1.2)
        rx1, rx2 = max(0, ux1 - side), min(w, ux2 + side)
        ry1, ry2 = max(0, uy1 - uh * 0.4), min(h, uy2 + max(uh, uw) * 2.0)
        crop = frame_bgr[int(ry1):int(ry2), int(rx1):int(rx2)]
        if crop.size == 0:
            return [(n, c, b, None) for n, c, b in dets]

        _, _, pts = self.lm.detect(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        pts = pts + [rx1, ry1]

        cand = []
        for ids in (EAR_A, EAR_B):
            e = pts[ids]
            x1, y1 = e.min(0)
            x2, y2 = e.max(0)
            px, py = (x2 - x1) * self.pad, (y2 - y1) * self.pad
            cand.append(([max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)], e))

        out = []
        for name, conf, box in dets:
            best = max(cand, key=lambda c: _iou(box, c[0]))
            if _iou(box, best[0]) >= self.min_iou:
                out.append((name, conf, best[0], best[1]))
            else:
                out.append((name, conf, box, None))
        return out


def draw(frame_bgr: np.ndarray, refined: list) -> np.ndarray:
    vis = frame_bgr.copy()
    overlay = vis.copy()
    lw = max(2, int(max(vis.shape[:2]) / 400))
    for name, conf, box, poly in refined:
        col = COLORS.get(name, (0, 255, 0))
        x1, y1, x2, y2 = map(int, box)
        if poly is not None:
            p = poly.astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [p], col)
            cv2.polylines(vis, [p], True, col, lw, cv2.LINE_AA)
            for x, y in poly.astype(int):
                cv2.circle(vis, (x, y), lw + 1, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, lw if poly is None else 1, cv2.LINE_AA)
        tag = f"{name} {conf:.2f}" + ("" if poly is not None else " (box)")
        cv2.putText(vis, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)
