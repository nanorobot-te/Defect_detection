#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT_DIR}"

DEVICE="${1:-0}"
EPOCHS="${EPOCHS:-400}"
YOLO_BATCH="${YOLO_BATCH:-64}"
FRCNN_BATCH="${FRCNN_BATCH:-24}"
WORKERS="${WORKERS:-4}"
PATIENCE="${PATIENCE:-100}"
OPTIMIZER="${OPTIMIZER:-AdamW}"
LR0="${LR0:-0.001}"
LRF="${LRF:-0.01}"
MOMENTUM="${MOMENTUM:-0.9}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0005}"
DATASET_ROOT="${DATASET_ROOT:-data/The Welding Defect Dataset/The Welding Defect Dataset}"
PYTHON_BIN="${PYTHON_BIN:-/home/dy/anaconda3/envs/depthanythingv3/bin/python}"
RUN_TAG="${RUN_TAG:-e400}"

run_yolo() {
  local name="$1"
  local model="$2"
  local imgsz="$3"
  local augmentation="${4:-default}"
  local pretrained="${5:-}"
  local cmd=(
    "${PYTHON_BIN}" scripts/defect_detection/train/train_yolo.py
    --model "${model}"
    --dataset-root "${DATASET_ROOT}"
    --name "${name}_raw_${RUN_TAG}"
    --epochs "${EPOCHS}"
    --imgsz "${imgsz}"
    --batch "${YOLO_BATCH}"
    --device "${DEVICE}"
    --workers "${WORKERS}"
    --patience "${PATIENCE}"
    --optimizer "${OPTIMIZER}"
    --lr0 "${LR0}"
    --lrf "${LRF}"
    --momentum "${MOMENTUM}"
    --weight-decay "${WEIGHT_DECAY}"
    --warmup-epochs 3
    --close-mosaic 20
    --cos-lr
    --augmentation "${augmentation}"
  )
  if [[ -n "${pretrained}" ]]; then
    cmd+=(--pretrained "${pretrained}")
  fi
  "${cmd[@]}"
}

run_faster_rcnn() {
  "${PYTHON_BIN}" scripts/defect_detection/train/train_faster_rcnn.py     --dataset-root "${DATASET_ROOT}"     --name "welding_faster_rcnn_r50_fpn_raw_${RUN_TAG}"     --epochs "${EPOCHS}"     --batch "${FRCNN_BATCH}"     --device "${DEVICE%%,*}"     --workers "${WORKERS}"     --optimizer sgd     --lr 0.005     --momentum "${MOMENTUM}"     --weight-decay "${WEIGHT_DECAY}"     --eval-interval 5
}

run_yolo "welding_yolov8n" "yolov8n.pt" 640
run_yolo "welding_yolov8m" "yolov8m.pt" 640
run_yolo "welding_yolov8m_img960" "yolov8m.pt" 960
run_yolo "welding_yolov8m_cbam_img960"   "src/defect_detection/model/basemodel/detector/weld_yolov8m_cbam.yaml" 960 default "yolov8m.pt"
run_yolo "welding_yolov8m_p2_img960"   "src/defect_detection/model/basemodel/detector/weld_yolov8m_p2.yaml" 960 default "yolov8m.pt"
run_yolo "welding_yolov8m_strong_aug" "yolov8m.pt" 640 strong
run_yolo "welding_yolov9m" "yolov9m.pt" 640
run_yolo "welding_yolov10m" "yolov10m.pt" 640
run_yolo "welding_yolo11m" "yolo11m.pt" 640
run_yolo "welding_yolo12m" "yolo12m.pt" 640
run_yolo "welding_yolo26m" "yolo26m.pt" 640
run_faster_rcnn
