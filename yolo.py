"""
================================================================================
專案名稱：貓耳與剪耳（TNR Tipped Ear）物件偵測模型訓練與推論腳本（本機端最佳化版）
適用環境：Windows / Linux（NVIDIA GPU）或 Mac（Apple Silicon M1/M2/M3/M4）
模型架構：Ultralytics YOLO26（亦相容 YOLO11 / YOLOv8）
================================================================================

【本機環境安裝步驟（請在終端機 / CMD / PowerShell 依序執行）】
1. 建立並啟動獨立虛擬環境（避免與系統套件衝突）：
   python -m venv yolo_env
   # Windows 啟動：yolo_env\Scripts\activate
   # Mac/Linux 啟動：source yolo_env/bin/activate

2. 安裝支援 GPU 加速的 PyTorch（關鍵！直接 pip install ultralytics 預設常會裝到 CPU 版）：
   # 若為 Windows / Linux 且有 NVIDIA 顯示卡，請先執行這行（CUDA 12.4 版本）：
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   # 若為 Mac Apple Silicon 晶片，直接執行：pip install torch torchvision

3. 安裝 Ultralytics 與相關套件：
   pip install -U ultralytics roboflow pyyaml opencv-python

4. 準備資料集（二選一）：
   - 方式 A（推薦，免寫 API Key）：在 Roboflow 點擊 Export Dataset -> 格式選 YOLOv11
     -> 勾選「Download zip to computer」，將下載的 .zip 檔放到與本腳本同一個資料夾，
     並把檔名填入下方 CONFIG["LOCAL_DATASET_SOURCE"]。
   - 方式 B（自動下載）：將 LOCAL_DATASET_SOURCE 留空 ""，填入 Roboflow API Key 自動下載。
================================================================================
"""

import os
import sys
import glob
import yaml
import torch
import zipfile
from pathlib import Path
from ultralytics import YOLO


# ==============================================================================
# 1. 全域設定區
# ==============================================================================
CONFIG = {
    # --- 方式 A：本機離線資料集設定（優先使用）---
    # 若你已從 Roboflow 下載壓縮檔到本機，請填入路徑（例如 "./cat-ear.v1i.yolov11.zip" 或解壓縮後的資料夾）
    # 若想透過下方 API 自動下載，請維持空字串 ""
    # 目前指向 tools/autolabel_ears.py 自動產生的左右耳資料集（類別：left_ear / right_ear）
    "LOCAL_DATASET_SOURCE": "./.tmp/det_dataset",

    # --- 方式 B：Roboflow API 自動下載設定（當 LOCAL_DATASET_SOURCE 為空時啟用）---
    "ROBOFLOW_API_KEY": "YOUR_ROBOFLOW_API_KEY",
    "WORKSPACE_ID": "yous-workspace",       # 請替換為 Roboflow 顯示的 workspace slug
    "PROJECT_ID": "cat-ear",                # 請替換為 Roboflow 顯示的 project slug
    "VERSION_NUMBER": 1,                    # 你的資料集版本號（例如 Version 1 就填 1）
    "EXPORT_FORMAT": "yolov11",             # 通用 YOLO 標註格式（適用於 YOLO26 / YOLO11 / YOLOv8）

    # --- 模型與訓練超參數設定 ---
    # - "yolo26n.pt"：極輕量，適合文書筆電或邊緣裝置
    # - "yolo26s.pt"：推薦！兼顧速度與細節辨識力（較容易看清楚耳尖平切特徵）
    "MODEL_WEIGHTS": "yolo26s.pt",

    "EPOCHS": 100,                          # 最大訓練輪數（小型資料集建議 80~120 輪）
    "PATIENCE": 25,                         # 早停機制：若連續 25 輪驗證集表現無提升則自動停止，防止過擬合
    "IMGSZ": 640,                           # 輸入影像解析度（與 Roboflow Resize 設定一致即可）
    "BATCH_SIZE": 16,                       # 預設批次大小（程式會依本機 GPU VRAM 大小自動安全降載）
    "WORKERS": 0 if os.name == "nt" else 4, # Windows 本機自動設為 0 避免多執行緒報錯，Mac/Linux 設為 4

    # --- 輸出路徑設定 ---
    "DATASET_DIR": "./cat_ear_dataset",     # 資料集解壓縮與存放目錄
    "PROJECT_OUTPUT": os.path.abspath("./runs/cat_ear"),  # 訓練權重與圖表儲存目錄（絕對路徑，避免被放到 runs/detect 底下）
    "RUN_NAME": "yolo26s_lr_ears",          # 本次訓練實驗名稱
}


def get_api_key(default: str) -> str:
    """優先讀取環境變數 / .env 的 ROBOFLOW_API_KEY，否則用 CONFIG 內的值。"""
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key and os.path.exists(".env"):
        with open(".env", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("ROBOFLOW_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key or default

def detect_compute_device(config: dict) -> str:
    """
    自動偵測本機硬體加速裝置（NVIDIA CUDA GPU / Apple MPS / CPU），
    並依據本機顯示卡記憶體（VRAM）自動微調 BATCH_SIZE，避免筆電或桌機顯卡記憶體爆掉（OOM）。
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[硬體環境] 偵測到本機 NVIDIA GPU: {gpu_name} (VRAM: {vram_gb:.1f} GB)")

        # 針對常見筆電顯示卡（如 RTX 3050/4050/4060 4GB~8GB）自動調整安全 Batch Size
        if vram_gb < 5.0 and config["BATCH_SIZE"] > 4:
            config["BATCH_SIZE"] = 4
            print("[VRAM 保護] 顯示卡記憶體小於 5GB，已自動將 BATCH_SIZE 調整為 4 以防記憶體不足。")
        elif vram_gb < 8.5 and config["BATCH_SIZE"] > 8:
            config["BATCH_SIZE"] = 8
            print("[VRAM 保護] 顯示卡記憶體小於 8.5GB，已自動將 BATCH_SIZE 調整為 8 以確保穩定訓練。")

        return "0"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[硬體環境] 偵測到 Mac Apple Silicon GPU (MPS 加速)")
        if config["BATCH_SIZE"] > 8:
            config["BATCH_SIZE"] = 8
        return "mps"
    else:
        print("[警告] 未偵測到 GPU，目前將使用本機 CPU 訓練（161 張圖約需 20~40 分鐘）。")
        print("       若你有 NVIDIA 顯卡卻顯示此訊息，請確認已安裝 CUDA 版 PyTorch。")
        config["BATCH_SIZE"] = min(config["BATCH_SIZE"], 8)
        return "cpu"


def download_and_verify_dataset(config: dict) -> str:
    """
    準備資料集（支援直接讀取本機 ZIP/資料夾），
    並驗證 data.yaml 與將路徑轉換為本機絕對路徑。
    回傳：data.yaml 的完整路徑
    """
    local_source = config.get("LOCAL_DATASET_SOURCE", "").strip()

    if local_source:
        if not os.path.exists(local_source):
            raise FileNotFoundError(f"找不到指定的本機資料集路徑：{local_source}")

        if local_source.lower().endswith(".zip"):
            print(f"\n[步驟 1/4] 正在解壓縮本機資料集：{local_source} -> {config['DATASET_DIR']} ...")
            os.makedirs(config["DATASET_DIR"], exist_ok=True)
            with zipfile.ZipFile(local_source, "r") as zip_ref:
                zip_ref.extractall(config["DATASET_DIR"])
            dataset_location = config["DATASET_DIR"]
        else:
            print(f"\n[步驟 1/4] 正在載入本機資料集資料夾：{local_source} ...")
            dataset_location = local_source
    else:
        api_key = get_api_key(config["ROBOFLOW_API_KEY"])
        if not api_key or api_key == "YOUR_ROBOFLOW_API_KEY":
            raise ValueError(
                "尚未設定資料集來源！請選擇以下任一方式：\n"
                "1. 在 Roboflow 下載資料集 ZIP 到本機，並將檔名填入 CONFIG['LOCAL_DATASET_SOURCE']。\n"
                "2. 或填入 CONFIG['ROBOFLOW_API_KEY'] 讓程式自動下載。"
            )

        from roboflow import Roboflow  # 只有走 API 下載才需要安裝 roboflow

        print(f"\n[步驟 1/4] 正在從 Roboflow 下載資料集 ({config['PROJECT_ID']} v{config['VERSION_NUMBER']})...")
        rf = Roboflow(api_key=api_key)
        project = rf.workspace(config["WORKSPACE_ID"]).project(config["PROJECT_ID"])
        version = project.version(config["VERSION_NUMBER"])

        dataset = version.download(
            model_format=config["EXPORT_FORMAT"],
            location=config["DATASET_DIR"],
            overwrite=True
        )
        dataset_location = dataset.location

    data_yaml_path = os.path.join(dataset_location, "data.yaml")
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"在 {dataset_location} 中找不到 data.yaml，請確認資料集結構是否完整。")

    # 讀取並檢查 data.yaml 內容，確保 3 個類別標籤正確載入
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    # 強制改寫為本機絕對路徑，解決 Windows / Mac 下相對路徑常找不到圖片的問題
    dataset_abs_dir = os.path.abspath(dataset_location)
    data_cfg["path"] = dataset_abs_dir
    data_cfg["train"] = os.path.join(dataset_abs_dir, "train", "images")
    data_cfg["val"] = os.path.join(dataset_abs_dir, "valid", "images")
    if os.path.exists(os.path.join(dataset_abs_dir, "test", "images")):
        data_cfg["test"] = os.path.join(dataset_abs_dir, "test", "images")

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, allow_unicode=True)

    print(f"[資料集確認] 類別總數 (nc): {data_cfg.get('nc')}")
    print(f"[資料集確認] 類別名稱 (names): {data_cfg.get('names')}")
    return data_yaml_path


def train_model(data_yaml_path: str, device: str, config: dict) -> tuple:
    """
    載入預訓練權重並針對貓耳偵測任務進行微調訓練（Fine-tuning）。
    回傳：(訓練完成的 YOLO 模型物件, 最佳權重 best.pt 路徑)
    """
    print(f"\n[步驟 2/4] 正在載入預訓練模型 {config['MODEL_WEIGHTS']} 並開始訓練...")
    model = YOLO(config["MODEL_WEIGHTS"])

    # 針對「小型資料集 + 貓耳細微特徵」量身調整的訓練與資料擴增參數
    results = model.train(
        data=data_yaml_path,
        epochs=config["EPOCHS"],
        patience=config["PATIENCE"],
        imgsz=config["IMGSZ"],
        batch=config["BATCH_SIZE"],
        device=device,
        workers=config["WORKERS"],
        project=config["PROJECT_OUTPUT"],
        name=config["RUN_NAME"],
        exist_ok=True,
        plots=True,                 # 自動產生混淆矩陣 (Confusion Matrix) 與訓練曲線圖

        # --- 針對貓耳辨識的資料擴增微調 ---
        fliplr=0.0,                 # 必須關閉：類別是 left_ear / right_ear，水平翻轉會讓標籤左右對調
        flipud=0.0,                 # 嚴禁上下翻轉（0.0），避免產生不自然的倒立貓耳特徵
        degrees=15.0,               # 隨機旋轉 ±15 度，模擬貓咪歪頭或相機傾斜
        scale=0.3,                  # 隨機縮放 ±30%，適應遠拍與近拍實拍距離差異
        hsv_h=0.015,                # 輕微色調變化
        hsv_s=0.4,                  # 飽和度變化，適應不同毛色與環境光
        hsv_v=0.4,                  # 明度變化，應對室內暗處與戶外強光實拍
        mosaic=0.8,                 # 開啟 Mosaic 拼接增強（提升小目標如耳朵的偵測能力）
        close_mosaic=15,            # 最後 15 輪關閉 Mosaic，讓模型在真實完整畫面收斂得更精準
    )

    best_weights_path = str(model.trainer.best)
    print(f"\n[訓練完成] 最佳模型權重已儲存至：{best_weights_path}")
    return model, best_weights_path


def evaluate_and_export(best_weights_path: str, data_yaml_path: str, device: str):
    """
    使用最佳權重在驗證集／測試集進行評估，並示範匯出 ONNX 通用部署格式。
    """
    print("\n[步驟 3/4] 正在評估最佳模型表現...")
    best_model = YOLO(best_weights_path)

    # 若資料集包含 test 切分則優先評估 test，否則評估 val
    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    eval_split = "test" if "test" in data_cfg else "val"

    metrics = best_model.val(data=data_yaml_path, split=eval_split, device=device)
    print(f"--- 評估結果 ({eval_split} set) ---")
    print(f"mAP@50     : {metrics.box.map50:.4f}  (越高越好，一般 >0.85 即具備實用水準)")
    print(f"mAP@50-95  : {metrics.box.map:.4f}  (嚴格邊界框精準度指標)")
    print(f"Precision  : {metrics.box.mp:.4f}  (精確率：減少把正常耳誤判為剪耳)")
    print(f"Recall     : {metrics.box.mr:.4f}  (召回率：減少漏抓真實剪耳)")

    # 匯出為 ONNX 格式，方便日後整合至 FastAPI、網頁後端或邊緣裝置推論
    try:
        onnx_path = best_model.export(format="onnx", imgsz=CONFIG["IMGSZ"])
        print(f"[模型匯出] 已成功匯出 ONNX 模型至：{onnx_path}")
    except Exception as e:
        print(f"[提示] ONNX 匯出略過（若需匯出請安裝 onnx 套件）：{e}")


def run_test_inference(best_weights_path: str, data_yaml_path: str, conf_threshold: float = 0.35):
    """
    自動抽取測試集（或自訂實拍資料夾）中的圖片進行推論視覺化，將結果存成圖片方便檢視。
    """
    print("\n[步驟 4/4] 正在執行測試圖片推論與視覺化...")
    model = YOLO(best_weights_path)

    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    # 優先從 test/images 找圖片，若無則從 valid/images 找
    test_img_dir = data_cfg.get("test") or data_cfg.get("val")
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        image_paths.extend(glob.glob(os.path.join(test_img_dir, ext)))

    if not image_paths:
        print("[提示] 找不到可供推論的測試圖片，略過推論步驟。")
        return

    # 抽取最多 10 張圖片進行推論並儲存標註結果圖
    sample_images = image_paths[:10]
    output_dir = os.path.join(CONFIG["PROJECT_OUTPUT"], "inference_preview")

    results = model.predict(
        source=sample_images,
        conf=conf_threshold,        # 信心度門檻（實測若發現誤判多可調高至 0.45~0.5）
        iou=0.45,
        save=True,
        project=CONFIG["PROJECT_OUTPUT"],
        name="inference_preview",
        exist_ok=True
    )

    for res in results:
        img_name = os.path.basename(res.path)
        detected_labels = [
            f"{model.names[int(cls_id)]} ({float(conf):.2f})"
            for cls_id, conf in zip(res.boxes.cls, res.boxes.conf)
        ]
        summary = ", ".join(detected_labels) if detected_labels else "未偵測到目標"
        print(f"  - {img_name}: {summary}")

    print(f"\n[視覺化完成] 畫好預測框的測試圖片已儲存於：{output_dir}")
    print("建議檢查 runs/cat_ear/yolo26s_v1/confusion_matrix.png 以分析各類別混淆情況！")


def main():
    """
    主執行流程入口
    """
    try:
        print("==================================================")
        print("啟動貓耳辨識 YOLO 本機端訓練自動化流程")
        print("==================================================")

        device = detect_compute_device(CONFIG)
        data_yaml_path = download_and_verify_dataset(CONFIG)
        _, best_weights_path = train_model(data_yaml_path, device, CONFIG)
        evaluate_and_export(best_weights_path, data_yaml_path, device)
        run_test_inference(best_weights_path, data_yaml_path, conf_threshold=0.35)

    except Exception as error:
        print(f"\n[執行發生錯誤] {error}", file=sys.stderr)
        print("\n常見排錯檢查清單：", file=sys.stderr)
        print("1. 確認已在 Roboflow 完成標註並點擊 Generate 產生 Version 1。", file=sys.stderr)
        print("2. 確認 CONFIG 中的 ROBOFLOW_API_KEY、WORKSPACE_ID、PROJECT_ID 填寫正確。", file=sys.stderr)
        print("3. 若發生 CUDA out of memory，請將 CONFIG['BATCH_SIZE'] 調降為 8 或 4。", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()