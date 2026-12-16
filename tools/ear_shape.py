"""
耳朵形狀檢查（不需訓練）：用 SAM2 分割耳朵，量測耳朵上緣輪廓，找出缺口或被剪平的耳尖。

指標（皆以耳朵高度 H 或寬度 W 正規化）：
  notch_depth ：上緣「兩側都有更高點」的凹陷最大深度 / H   -> V 形或不規則缺口
  tip_width   ：最高點往下 TIP_BAND*H 範圍內的寬度 / W      -> 平剪耳尖（耳尖變寬變平）

用法（單獨測試）：python tools/ear_shape.py 圖片路徑 x1 y1 x2 y2
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import SAM

ROOT = Path(__file__).resolve().parent.parent
SAM_WEIGHTS = ROOT / "sam2.1_t.pt"
TIP_BAND = 0.08


class EarShape:
    def __init__(self, device=None):
        self.sam = SAM(str(SAM_WEIGHTS) if SAM_WEIGHTS.exists() else "sam2.1_t.pt")
        self.device = device

    def segment(self, img_bgr, box):
        """回傳耳朵遮罩（與原圖同尺寸的 uint8），失敗回傳 None。"""
        x1, y1, x2, y2 = [float(v) for v in box]
        cx, cy = (x1 + x2) / 2, y1 + (y2 - y1) / 3      # 提示點：耳框中上方（耳朵內側）
        r = self.sam.predict(img_bgr, bboxes=[[x1, y1, x2, y2]], points=[[cx, cy]], labels=[1],
                             device=self.device, verbose=False)[0]
        if r.masks is None or len(r.masks.data) == 0:
            return None
        mk = (r.masks.data[0].cpu().numpy() > 0.5).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mk)
        if n <= 1:
            return None
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))   # 只留最大區塊
        return (lab == k).astype(np.uint8)

    @staticmethod
    def measure(mask):
        """
        由耳朵輪廓計算（不受耳朵傾斜影響）：
          tip_gap ：最小外接三角形的頂點（最上方那個）到輪廓的距離 / 三角形高 -> 耳尖被剪平
          notch   ：輪廓上半部最深的凹陷（convexity defect）/ 耳朵尺寸        -> 缺口
        遮罩不合理時回傳 None。
        """
        ys, xs = np.nonzero(mask)
        if len(xs) < 200:
            return None
        y0, y1 = ys.min(), ys.max()
        W, H = xs.max() - xs.min() + 1, y1 - y0 + 1
        if W < 16 or H < 16:
            return None
        k = max(3, int(min(W, H) / 30) | 1)               # 先輕微平滑，壓掉毛髮鋸齒
        sm = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        cs, _ = cv2.findContours(sm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            return None
        c = max(cs, key=cv2.contourArea)
        if len(c) < 10:
            return None
        size = float(np.sqrt(cv2.contourArea(c)))

        # 耳尖缺損
        _, tri = cv2.minEnclosingTriangle(c.astype(np.float32))
        tri = tri.reshape(3, 2)
        a = int(np.argmin(tri[:, 1]))
        apex, p, q = tri[a], tri[(a + 1) % 3], tri[(a + 2) % 3]
        tri_h = abs(np.cross(q - p, apex - p)) / (np.linalg.norm(q - p) + 1e-6)
        pts = c.reshape(-1, 2).astype(np.float32)
        tip_gap = float(np.min(np.linalg.norm(pts - apex, axis=1))) / (tri_h + 1e-6)

        # 缺口：只看上半部（避開耳根與頭部交界的凹陷）
        notch = 0.0
        hull = cv2.convexHull(c, returnPoints=False)
        if hull is not None and len(hull) > 3:
            try:
                defects = cv2.convexityDefects(c, hull)
            except cv2.error:
                defects = None
            if defects is not None:
                for s, e, f, d in defects[:, 0]:
                    fy = c[f][0][1]
                    if fy < y0 + 0.5 * H:
                        notch = max(notch, d / 256.0 / size)
        return {"tip_gap": tip_gap, "notch": float(notch), "W": int(W), "H": int(H)}

    def check(self, img_bgr, box):
        mask = self.segment(img_bgr, box)
        if mask is None:
            return None, None
        return self.measure(mask), mask


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1])
    es = EarShape()
    m, _ = es.check(img, [float(v) for v in sys.argv[2:6]])
    print(m)
