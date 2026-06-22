from pathlib import Path

from .faster_rcnn_detector import build_faster_rcnn_resnet50_fpn
from .yolo_detector import load_yolo_model, yolo_metrics_to_dict

DETECTOR_CONFIG_DIR = Path(__file__).resolve().parent
WELD_YOLOV8M_P2_YAML = DETECTOR_CONFIG_DIR / "weld_yolov8m_p2.yaml"
WELD_YOLOV8M_CBAM_YAML = DETECTOR_CONFIG_DIR / "weld_yolov8m_cbam.yaml"

__all__ = [
    "DETECTOR_CONFIG_DIR",
    "WELD_YOLOV8M_P2_YAML",
    "WELD_YOLOV8M_CBAM_YAML",
    "build_faster_rcnn_resnet50_fpn",
    "load_yolo_model",
    "yolo_metrics_to_dict",
]
