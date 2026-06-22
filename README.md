# Welding Defect Detection

Detection-only project for the original three-class welding dataset.

## 写在前面
做PPT或者写报告可参考我的设计历程，首先我考虑了传统的检测方法Faster-RCNN,但是经过测试发现YOLO系列的优于RCNN，因此我引进了YOLOv8n,经过测试我发现YOLOv8m优于YOLOv8n,因此在此基础上我对比了YOLOv8m-YOLOv26m,发现小数据上YOLOv8m更优，因此基于YOLOv8m,做了一些改进，比如数据增强，加注意力模块和加多检测头,最后发现YOLOV8m+TTA为最优(在这个数据集上)

## Dataset

~~~text
data/The Welding Defect Dataset/The Welding Defect Dataset
~~~

Classes: Bad Weld, Good Weld, Defect.

## Retained Methods

The codebase retains only methods represented under `outputs/detection`:

- YOLOv8n
- YOLOv8m
- YOLOv8m at 960
- YOLOv8m-CBAM at 960
- YOLOv8m-P2 at 960
- YOLOv8m with strong augmentation
- YOLOv8m with test-time augmentation (shares the YOLOv8m weights)
- YOLOv9m
- YOLOv10m
- YOLO11m
- YOLO12m
- YOLO26m
- Faster R-CNN ResNet50-FPN

The `outputs/detection` directory is treated as experiment data and is not
modified by cleanup scripts.

## Structure

~~~text
src/defect_detection/
├── data/
│   ├── welding_detection_dataset.py
│   └── welding_yolo_dataset.py
├── model/basemodel/detector/
│   ├── faster_rcnn_detector.py
│   ├── weld_yolov8m_cbam.yaml
│   ├── weld_yolov8m_p2.yaml
│   └── yolo_detector.py
└── trainer/
    └── detection_metrics.py

scripts/defect_detection/
├── train/
│   ├── train_all_methods_100.sh
│   ├── train_faster_rcnn.py
│   └── train_yolo.py
├── eval/evaluate_yolo.py
├── infer/predict_yolo.py
└── test/
    ├── benchmark_all.py
    └── data/
        ├── images/
        └── labels/
~~~

## Training

All retained methods:

~~~bash
scripts/defect_detection/train/train_all_methods_100.sh 0
~~~

Defaults: 400 epochs, YOLO batch 64, Faster R-CNN batch 24, original welding
dataset.

Single YOLO method:

~~~bash
/home/dy/anaconda3/envs/depthanythingv3/bin/python \
  scripts/defect_detection/train/train_yolo.py \
  --model yolov8m.pt \
  --name welding_yolov8m_raw_e400 \
  --epochs 400 --imgsz 640 --batch 64 --device 0
~~~

## Evaluation

### Unified Benchmark

Evaluate all retained methods:

~~~bash
/home/dy/anaconda3/envs/depthanythingv3/bin/python -B \
  scripts/defect_detection/test/benchmark_all.py \
  --methods all \
  --device 0 \
  --batch 16 \
  --faster-batch 4 \
  --visualizations 12 \
  --half
~~~

The default test data is read from:

~~~text
scripts/defect_detection/test/data/images/
scripts/defect_detection/test/data/labels/
~~~

Each run creates a new timestamped output directory by default:

~~~text
scripts/defect_detection/test/runs/YYYYMMDD_HHMMSS/
├── benchmark_config.json
├── benchmark_results.json
├── summary.csv
├── per_class_metrics.csv
├── metrics/
│   └── METHOD.json
├── figures/
│   ├── overall_map.png
│   ├── per_class_map.png
│   ├── accuracy_speed_tradeoff.png
│   └── precision_recall.png
└── visualizations/
    └── METHOD/
        ├── contact_sheet.jpg
        └── *.jpg
~~~

The benchmark only produces metrics and visualizations. 

Available method keys:

~~~text
yolov8n, yolov8m, yolov8m_960, yolov8m_cbam_960,
yolov8m_p2_960, yolov8m_strong_aug, yolov8m_tta,
yolov9m, yolov10m, yolo11m, yolo12m, yolo26m,
faster_rcnn_r50_fpn
~~~

Evaluate selected methods:

~~~bash
/home/dy/anaconda3/envs/depthanythingv3/bin/python -B \
  scripts/defect_detection/test/benchmark_all.py \
  --methods yolov8m,yolov8m_tta,yolov10m \
  --device 0
~~~

Reported metrics include mAP50, mAP50-95, precision, recall, F1, per-class
metrics, latency, throughput, parameter count, and peak CUDA memory.

### Single YOLO Checkpoint

~~~bash
/home/dy/anaconda3/envs/depthanythingv3/bin/python \
  scripts/defect_detection/eval/evaluate_yolo.py \
  --checkpoint outputs/detection/welding_yolov8m_raw_e400/weights/best.pt \
  --split test --imgsz 640 --batch 64 --device 0
~~~

## Weights

Trained experiment weights and metrics remain under:

~~~text
outputs/detection/METHOD/weights/
outputs/detection/METHOD/test_metrics.json
~~~

