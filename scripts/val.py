# -*- coding: utf-8 -*-
"""
Fire & Smoke Segmentation - Validation script.

ارزیابی مدل روی split دلخواه و ذخیره متریک‌ها (Precision / Recall / mAP / F1) در JSON.

Usage:
    python scripts/val.py --model runs/segment/exp1_yolov8n-seg/weights/best.pt --data data.yaml --split test
"""

import argparse
import json
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="ارزیابی مدل قطعه‌بندی آتش و دود")
    parser.add_argument("--model", default="runs/segment/exp1_yolov8n-seg/weights/best.pt")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.val(data=args.data, split=args.split, imgsz=args.imgsz)

    # B = Box و M = Mask؛ در مسئله قطعه‌بندی، متریک ماسک معیار اصلی است
    metrics = {k: float(v) for k, v in results.results_dict.items()}

    precision = metrics.get("metrics/precision(M)", metrics.get("metrics/precision(B)"))
    recall = metrics.get("metrics/recall(M)", metrics.get("metrics/recall(B)"))
    if precision and recall:
        metrics["F1_score"] = 2 * precision * recall / (precision + recall)

    out_path = Path(args.model).parent / "val_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(json.dumps(metrics, indent=2))
    print("متریک‌ها ذخیره شد در:", out_path)


if __name__ == "__main__":
    main()
