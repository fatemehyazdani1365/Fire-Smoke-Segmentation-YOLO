# -*- coding: utf-8 -*-
"""
Fire & Smoke Segmentation - Export script.

تبدیل مدل نهایی به فرمت استقرار مثل ONNX.

Usage:
    python scripts/export.py --model runs/segment/exp1_yolov8n-seg/weights/best.pt --format onnx
"""

import argparse

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="تبدیل وزن آموزش‌دیده به فرمت استقرار")
    parser.add_argument("--model", default="runs/segment/exp1_yolov8n-seg/weights/best.pt")
    parser.add_argument("--format", default="onnx", choices=["onnx", "tflite", "coreml", "tensorrt", "openvino"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12, help="نسخه opset برای ONNX")
    parser.add_argument("--no-simplify", dest="simplify", action="store_false", help="غیرفعال کردن ساده‌سازی گراف ONNX")
    args = parser.parse_args()

    model = YOLO(args.model)
    exported = model.export(format=args.format, imgsz=args.imgsz, opset=args.opset, simplify=args.simplify)

    print("مدل Export شد در مسیر:", exported)


if __name__ == "__main__":
    main()
