# -*- coding: utf-8 -*-
"""
Fire & Smoke Segmentation - Inference script.

استنتاج روی تصاویر یا ویدیوهای جدید (خارج از دیتاست آموزشی).

Usage:
    python scripts/infer.py --model weights/best.onnx --source path/to/images_or_video --conf 0.4
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="استنتاج مدل قطعه‌بندی روی داده جدید")
    parser.add_argument("--model", default="weights/best.pt", help="مسیر best.pt یا best.onnx")
    parser.add_argument("--source", required=True, help="مسیر عکس/ویدیو، پوشه، یا URL")
    parser.add_argument("--conf", type=float, default=0.4, help="آستانه اطمینان")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--save-dir", default="runs/predict", help="پوشه ذخیره نتایج")
    args = parser.parse_args()

    model = YOLO(args.model)
    results = model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        save=True,
        project=str(Path(args.save_dir).parent),
        name=Path(args.save_dir).name,
        exist_ok=True,
    )

    print("تعداد ورودی پردازش‌شده:", len(results))
    print("نتایج ذخیره شد در:", Path(args.save_dir))


if __name__ == "__main__":
    main()
