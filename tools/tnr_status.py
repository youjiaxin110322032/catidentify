"""
貓咪結紮（TNR 剪耳）判斷：
  1. YOLO 偵測左右耳（runs/cat_ear/yolo26s_lr_ears）
  2. 每隻耳朵裁切後用分類器判斷「缺角 tipped / 完整 intact」（runs/cat_ear/tip_cls）
  3. 依位置把左右耳配成同一隻貓：任一耳缺角 -> 已結紮；兩耳完整 -> 未結紮；
     只看到一隻完整的耳朵 -> 無法確認（另一耳可能是剪耳）

判定原則：只要判斷到缺角就報「已結紮」（寧可多報，不漏掉剪耳貓）。
  - 每隻耳朵用原圖 + 左右翻轉各判一次，取較高的缺角機率
  - 分類器訓練資料含 tools/synth_tipped.py 合成的剪耳（平剪 / V 形缺口，各種視角）
  - TIP_THRESHOLD = 0.5：驗證集缺角 17/19 抓到；完整耳 60 隻有 4 隻被判缺角
  - 耳朵短邊 < MIN_EAR_PX 像素時太小，不判斷（標「太小」）
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
EAR_WEIGHTS = ROOT / "runs" / "cat_ear" / "yolo26s_lr_ears" / "weights" / "best.pt"
TIP_WEIGHTS = ROOT / "runs" / "cat_ear" / "tip_cls" / "weights" / "best.pt"
TIP_THRESHOLD = 0.5
TIP_IMGSZ = 320
MIN_EAR_PX = 32

RED, GREEN, GRAY = (230, 40, 40), (40, 200, 80), (200, 200, 200)   # RGB（PIL 用）


def _font(size):
    for f in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc", "/System/Library/Fonts/PingFang.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


class TNRDetector:
    def __init__(self, device=None, ear_conf=0.35, tip_threshold=TIP_THRESHOLD):
        self.ear_model = YOLO(str(EAR_WEIGHTS))
        self.tip_model = YOLO(str(TIP_WEIGHTS))
        self.tip_idx = [k for k, v in self.tip_model.names.items() if v == "tipped"][0]
        self.device = device
        self.ear_conf = ear_conf
        self.tip_threshold = tip_threshold

    def detect(self, frame_bgr):
        """回傳 cats: [{"ears": [ear,...], "status": str, "box": [x1,y1,x2,y2]}]
        ear: {"name", "conf", "box", "tip_prob", "tipped"}"""
        r = self.ear_model.predict(frame_bgr, conf=self.ear_conf, device=self.device, verbose=False)[0]
        h, w = frame_bgr.shape[:2]
        ears = []
        for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy):
            x1, y1, x2, y2 = [float(v) for v in b]
            ears.append({"name": r.names[int(c)], "conf": float(p), "box": [x1, y1, x2, y2]})
        if not ears:
            return []

        crops, idx = [], []
        for i, e in enumerate(ears):
            x1, y1, x2, y2 = (int(round(v)) for v in e["box"])
            crop = frame_bgr[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            e["tip_prob"], e["tipped"] = 0.0, False
            e["too_small"] = crop.size == 0 or min(crop.shape[:2]) < MIN_EAR_PX
            if not e["too_small"]:
                crops += [crop, np.ascontiguousarray(crop[:, ::-1])]   # 原圖 + 左右翻轉
                idx.append(i)
        if crops:
            rs = self.tip_model.predict(crops, imgsz=TIP_IMGSZ, device=self.device, verbose=False)
            for k, i in enumerate(idx):
                p = max(float(rs[2 * k].probs.data[self.tip_idx]), float(rs[2 * k + 1].probs.data[self.tip_idx]))
                ears[i]["tip_prob"] = p
                ears[i]["tipped"] = p >= self.tip_threshold

        return [self._summarize(g) for g in self._group(ears)]

    @staticmethod
    def _group(ears):
        """把 left_ear 與其右側最近的 right_ear 配成一隻貓。"""
        lefts = sorted([e for e in ears if e["name"] == "left_ear"], key=lambda e: e["box"][0])
        rights = [e for e in ears if e["name"] == "right_ear"]
        groups = []
        for le in lefts:
            lw = le["box"][2] - le["box"][0]
            lc = np.array([(le["box"][0] + le["box"][2]) / 2, (le["box"][1] + le["box"][3]) / 2])
            best, best_d = None, None
            for re_ in rights:
                rc = np.array([(re_["box"][0] + re_["box"][2]) / 2, (re_["box"][1] + re_["box"][3]) / 2])
                d = np.linalg.norm(rc - lc)
                if rc[0] > lc[0] and d < 4 * lw and (best_d is None or d < best_d):
                    best, best_d = re_, d
            if best is not None:
                rights.remove(best)
                groups.append([le, best])
            else:
                groups.append([le])
        groups += [[re_] for re_ in rights]
        return groups

    @staticmethod
    def _summarize(group):
        if any(e["tipped"] for e in group):
            status = "已結紮"
        elif len(group) == 2 and not any(e["too_small"] for e in group):
            status = "未結紮"
        else:
            status = "無法確認"
        boxes = np.array([e["box"] for e in group])
        box = [boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()]
        return {"ears": group, "status": status, "box": box}


def draw(frame_bgr, cats, header=None):
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(img)
    s = max(img.size) / 1000
    lw = max(2, int(3 * s))
    f_ear, f_cat = _font(max(14, int(20 * s))), _font(max(18, int(32 * s)))

    for cat in cats:
        for e in cat["ears"]:
            col = RED if e["tipped"] else (GRAY if e["too_small"] else GREEN)
            d.rectangle(e["box"], outline=col, width=lw * (2 if e["tipped"] else 1))
            tag = f"缺角 {e['tip_prob']:.2f}" if e["tipped"] else ("太小" if e["too_small"] else "完整")
            x1, y1 = e["box"][0], e["box"][3] + 2
            tb = d.textbbox((x1, y1), tag, font=f_ear)
            d.rectangle(tb, fill=col)
            d.text((x1, y1), tag, font=f_ear, fill="white")

        col = {"已結紮": RED, "未結紮": GREEN}.get(cat["status"], GRAY)
        label = cat["status"] + ("（耳朵不完整或太小）" if cat["status"] == "無法確認" else "")
        x1, y1 = cat["box"][0], cat["box"][1]
        tb = d.textbbox((0, 0), label, font=f_cat)
        th = tb[3] - tb[1] + 10
        y = max(0, y1 - th - 4)
        d.rectangle((x1, y, x1 + tb[2] - tb[0] + 12, y + th), fill=col)
        d.text((x1 + 6, y + 2), label, font=f_cat, fill="white")

    if header:
        d.text((10, 8), header, font=_font(max(16, int(22 * s))), fill=(0, 255, 0),
               stroke_width=2, stroke_fill="black")
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
