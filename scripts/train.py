# -*- coding: utf-8 -*-
"""
Fire & Smoke Segmentation - Training script (YOLOv8-seg).

Usage:
    python scripts/train.py --model yolov8n-seg.pt --data data.yaml --epochs 50 --imgsz 640
"""

import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(
        description="آموزش مدل قطعه‌بندی آتش و دود با Ultralytics YOLO"
    )
    parser.add_argument(
        "--model", default="yolov8n-seg.pt", help="مدل پایه سبک (yolov8n-seg) یا سنگین‌تر (yolov8s-seg)"
    )
    parser.add_argument("--data", default="data.yaml", help="مسیر فایل data.yaml دیتاست ادغام‌شده")
    parser.add_argument("--epochs", type=int, default=50, help="تعداد دورهای آموزش")
    parser.add_argument("--imgsz", type=int, default=640, help="اندازه ورودی تصویر")
    parser.add_argument("--batch", type=int, default=16, help="اندازه batch")
    parser.add_argument("--name", default="exp1_yolov8n-seg", help="نام پوشه اجرا")
    parser.add_argument("--device", default="0", help="شماره GPU یا cpu")
    parser.add_argument("--resume", action="store_true", help="ادامه آموزش از last.pt")
    args = parser.parse_args()

    model = YOLO(args.model)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        seed=42,
        patience=15,  # اگر ۱۵ دور پیاپی بهبودی نباشد، آموزش زودهنگام متوقف می‌شود
        resume=args.resume,
    )

    print("آموزش تمام شد. بهترین وزن: runs/segment/%s/weights/best.pt" % args.name)


if __name__ == "__main__":
    main()
