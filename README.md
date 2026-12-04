# Fire & Smoke Segmentation with YOLOv8-seg

Instance segmentation of **fire** and **smoke** regions in images/video frames for CCTV-based early fire-warning systems. University AI course project (Industrial YOLO assignment, task #9 - instance segmentation).

Trained and compared with Ultralytics YOLOv8-seg checkpoints: a lightweight **yolov8n-seg** baseline vs a heavier **yolov8s-seg**, then exported to **ONNX** for deployment and tested on new images.

## 1. Project Overview

- **Problem:** classic CCTV fire alarms rely on pixel heuristics and produce many false alarms. An instance-segmentation model localizes fire and smoke precisely and can trigger early warnings.
- **Industrial value:** monitoring of warehouses, tunnels, power rooms and public spaces; pixel-accurate masks allow estimating the burning area (fire spread), not just a bounding box.
- **Approach:** fine-tune YOLOv8-seg checkpoints on a merged fire/smoke dataset, compare two model capacities under identical hyperparameters, export the best model to ONNX and run inference on external data.

## 2. Dataset

| Source | Images | Classes | Annotation |
|---|---|---|---|
| [fire-smoke-mx4z8](https://universe.roboflow.com/latifa-sassi-zqgnz/fire-smoke-mx4z8) (CC BY 4.0) | ~9,010 | fire, smoke | boxes -> converted to rectangular masks |
| [fire-smoke-lzyry](https://universe.roboflow.com/gradproject-4qcgs/fire-smoke-lzyry) (CC BY 4.0) | ~6,256 | fire, smoke, other | boxes -> converted to rectangular masks |
| [fire-and-smoke-segmentation](https://universe.roboflow.com/roboflow-universe-projects/fire-and-smoke-segmentation) (CC BY 4.0) | 201 | fire, smoke | real polygon masks |

**Merge pipeline** (notebook, Phase 1): class-name normalization + unified schema, bbox-to-rectangular-polygon conversion for box-annotated sources, merge of all splits, fixed train cap (`MAX_TRAIN_IMAGES`) for the free-Colab compute budget, and an absolute-path `data.yaml`.

| Split | Images | fire | other | smoke |
|---|---|---|---|---|
| train | 12000 | 15352 | 3293 | 9799 |
| valid | 2979 | 3947 | 1024 | 2235 |
| test | 1792 | 2518 | 565 | 1326 |

**Important note:** two of the three sources only provide bounding boxes, so their "masks" are rectangular polygons converted from boxes (implemented in `convert_label_line`). Only the third source has real polygon masks. This limitation is discussed in the Error Analysis section.

## 3. Installation & Usage

```bash
pip install -r requirements.txt
```

Training / evaluation / export / inference with the provided scripts:

```bash
python scripts/train.py  --model yolov8n-seg.pt --data data.yaml --epochs 50 --imgsz 640
python scripts/val.py    --model runs/segment/exp1_yolov8n-seg/weights/best.pt --data data.yaml --split test
python scripts/export.py --model runs/segment/exp1_yolov8n-seg/weights/best.pt --format onnx
python scripts/infer.py  --model weights/best.onnx --source path/to/images_or_video --conf 0.4
```

The full pipeline (download -> merge -> train -> evaluate -> export -> package) lives in
`notebooks/fire_smoke_segmentation_colab.ipynb` (Google Colab, T4 GPU).

## 4. Results & Metrics

Best experiment: **exp2_yolov8s-seg** (selected by mAP@50-95 on the test split).

| Experiment       |   Precision |   Recall |   mAP50 |   mAP50_95 |    F1 |
|:-----------------|------------:|---------:|--------:|-----------:|------:|
| exp1_yolov8n-seg |       0.883 |    0.936 |   0.926 |      0.785 | 0.909 |
| exp2_yolov8s-seg |       0.884 |    0.961 |   0.927 |      0.789 | 0.921 |

(Mask-level metrics on the test split; both box- and mask-level numbers are stored in `assets/metrics_comparison.csv`.)

![Learning curves](assets/learning_curves.png)

### Confusion Matrix

![Confusion matrix exp1](assets/confusion_exp1_yolov8n-seg.png)
![Confusion matrix exp2](assets/confusion_exp2_yolov8s-seg.png)

Per-class mAP50-95:

```json
{
  "exp1_yolov8n-seg": {
    "fire": 0.93,
    "other": 0.741,
    "smoke": 0.979
  },
  "exp2_yolov8s-seg": {
    "fire": 0.937,
    "other": 0.746,
    "smoke": 0.982
  }
}
```

## 5. Error Analysis

- Which class is weaker (fire vs smoke vs other)? Check the normalized confusion matrices and the per-class mAP above.
- Probable causes: class imbalance, smoke looking similar to clouds/fog, small or low-contrast fire regions in distant shots, and rectangular masks (converted from boxes) limiting mask-level IoU.
- Worst cases are illustrated in `assets/error_analysis_samples.png` (ground-truth count vs prediction count per image, conf=0.35).

## 6. Inference Samples

Predictions of the best model on new images outside the training set:

![Inference sample 1](assets/inference_sample_1.jpg)
![Inference sample 2](assets/inference_sample_2.jpg)
![Inference sample 3](assets/inference_sample_3.jpg)
![External sample](assets/external_sample_1.jpg)

## 7. Future Work

- Auto-labeling with SAM / Grounded-SAM to upgrade rectangular masks into precise polygon masks, then retrain.
- Larger backbone (yolov8m-seg / l) and higher `imgsz` (960+) on Colab Pro to improve small-fire recall.
- Video demo: temporal smoothing + tracking (`model.track`) to reduce flicker and false alarms on CCTV streams.
- TensorRT / CoreML export for edge deployment (Jetson, iPhone) - bonus requirement.
- Hyperparameter study: augmentation (mosaic, copy-paste), learning-rate schedule, image size.

## Repository Structure

```
Fire-Smoke-Segmentation-YOLO/
├── README.md            # this report
├── requirements.txt     # python dependencies
├── data.yaml            # merged dataset configuration
├── notebooks/           # Colab notebook (all 4 phases: data, train, eval, export)
├── scripts/             # train.py, val.py, export.py, infer.py
├── weights/             # best.pt + best.onnx
└── assets/              # sample outputs, charts, confusion matrix
```

## Credits & License

- Datasets: Roboflow Universe, CC BY 4.0 (links above).
- Model & code framework: Ultralytics YOLOv8 (AGPL-3.0 applies to derived code).
