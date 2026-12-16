"""
CatFLW 貓臉 48 點特徵點偵測（兩階段：臉部定位 -> 特徵點），在 CPU 上以 LiteRT 執行。
程式邏輯取自 cat-facial-landmarks-on-catflw-tflite.ipynb。

模型：hugocornellier/cat-face-landmarks（Hugging Face），權重授權 CC BY-NC 4.0（僅限非商業用途）。
下載：python -c "from huggingface_hub import snapshot_download as s; s('hugocornellier/cat-face-landmarks', local_dir='.tmp/catflw_model')"
"""

import contextlib
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from ai_edge_litert.compiled_model import CompiledModel
from ai_edge_litert.cpu_options import CpuOptions
from ai_edge_litert.hardware_accelerator import HardwareAccelerator
from ai_edge_litert.options import Options

NUM_LANDMARKS = 48
CROP_MARGIN = 0.10
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / ".tmp" / "catflw_model"


@contextlib.contextmanager
def _native_logs_hidden():
    sys.stderr.flush()
    saved, devnull = os.dup(2), os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 2)
    try:
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


class _LiteRtModel:
    def __init__(self, path: Path):
        with _native_logs_hidden():
            options = Options(HardwareAccelerator.CPU, cpu_options=CpuOptions(num_threads=os.cpu_count()))
            self.model = CompiledModel.from_file(str(path), options=options)
            self.inputs = self.model.create_input_buffers(0)
            self.outputs = self.model.create_output_buffers(0)
            (details,) = self.model.get_input_tensor_details("serving_default").values()
            self.size = details["shape"][1]
            self.output_len = self.model.get_output_buffer_requirements(0, 0)["buffer_size"] // 4
            self(np.zeros((self.size, self.size, 3), np.float32))

    def __call__(self, x):
        self.inputs[0].write(x[None].astype(np.float32))
        self.model.run_by_index(0, self.inputs, self.outputs)
        return self.outputs[0].read(self.output_len, np.float32)


class CatLandmarker:
    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR):
        model_dir = Path(model_dir)
        if not (model_dir / "cat_face_landmarks_full.tflite").exists():
            raise FileNotFoundError(f"找不到模型檔，請先下載到 {model_dir}（見本檔開頭說明）")
        self.localizer = _LiteRtModel(model_dir / "cat_face_localizer.tflite")
        self.landmarker = _LiteRtModel(model_dir / "cat_face_landmarks_full.tflite")

    def detect(self, image: Image.Image):
        """回傳 (臉框 x1,y1,x2,y2, 裁切框, 48x2 特徵點)，皆為原圖像素座標。"""
        image = image.convert("RGB")
        w, h = image.size

        size = self.localizer.size
        scale = min(size / w, size / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        px, py = (size - nw) // 2, (size - nh) // 2
        canvas = Image.new("RGB", (size, size))
        canvas.paste(image.resize((nw, nh), Image.Resampling.BILINEAR), (px, py))
        b = np.clip(self.localizer(np.asarray(canvas, np.float32) / 255.0), 0.0, 1.0) * size
        x1, x2 = sorted(np.clip([(b[0] - px) / scale, (b[2] - px) / scale], 0, w))
        y1, y2 = sorted(np.clip([(b[1] - py) / scale, (b[3] - py) / scale], 0, h))

        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = max(0.0, x1 - bw * CROP_MARGIN), max(0.0, y1 - bh * CROP_MARGIN)
        cx2, cy2 = min(float(w), x2 + bw * CROP_MARGIN), min(float(h), y2 + bh * CROP_MARGIN)
        crop = image.crop((cx1, cy1, cx2, cy2))
        size = self.landmarker.size
        x = np.asarray(crop.resize((size, size), Image.Resampling.BILINEAR), np.float32) / 255.0
        pts = np.clip(self.landmarker(x), 0.0, 1.0).reshape(NUM_LANDMARKS, 2)
        pts = pts * [crop.size[0], crop.size[1]] + [cx1, cy1]
        return (x1, y1, x2, y2), (cx1, cy1, cx2, cy2), pts
