from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Sequence

ROOT_DIR = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT_DIR / "src"
for path in (ROOT_DIR, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF

from defect_detection.data import detection_collate_fn
from defect_detection.model import (
    build_faster_rcnn_resnet50_fpn,
    load_yolo_model,
)
from defect_detection.trainer.detection_metrics import (
    _class_ap,
    _micro_precision_recall,
    compute_detection_metrics,
)

CLASS_NAMES = ["Bad Weld", "Good Weld", "Defect"]
CLASS_COLORS = {
    1: (40, 70, 230),
    2: (40, 180, 70),
    3: (210, 70, 180),
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class MethodSpec:
    key: str
    label: str
    checkpoint: str
    family: str
    eval_imgsz: int
    tta: bool = False


METHODS = [
    MethodSpec(
        "yolov8n",
        "YOLOv8n",
        "outputs/detection/welding_yolov8n_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolov8m",
        "YOLOv8m",
        "outputs/detection/welding_yolov8m_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolov8m_960",
        "YOLOv8m + 960",
        "outputs/detection/welding_yolov8m_img960_raw_e400/weights/best.pt",
        "yolo",
        960,
    ),
    MethodSpec(
        "yolov8m_cbam_960",
        "YOLOv8m-CBAM + 960",
        "outputs/detection/welding_yolov8m_cbam_img960_raw_e400/weights/best.pt",
        "yolo",
        960,
    ),
    MethodSpec(
        "yolov8m_p2_960",
        "YOLOv8m-P2 + 960",
        "outputs/detection/welding_yolov8m_p2_img960_raw_e400/weights/best.pt",
        "yolo",
        960,
    ),
    MethodSpec(
        "yolov8m_strong_aug",
        "YOLOv8m + Strong Aug",
        "outputs/detection/welding_yolov8m_strong_aug_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolov8m_tta",
        "YOLOv8m + TTA",
        "outputs/detection/welding_yolov8m_raw_e400/weights/best.pt",
        "yolo",
        640,
        tta=True,
    ),
    MethodSpec(
        "yolov9m",
        "YOLOv9m",
        "outputs/detection/welding_yolov9m_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolov10m",
        "YOLOv10m",
        "outputs/detection/welding_yolov10m_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolo11m",
        "YOLO11m",
        "outputs/detection/welding_yolo11m_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolo12m",
        "YOLO12m",
        "outputs/detection/welding_yolo12m_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "yolo26m",
        "YOLO26m",
        "outputs/detection/welding_yolo26m_raw_e400/weights/best.pt",
        "yolo",
        640,
    ),
    MethodSpec(
        "faster_rcnn_r50_fpn",
        "Faster R-CNN R50-FPN",
        "outputs/detection/welding_faster_rcnn_r50_fpn_raw_e400/weights/best.pt",
        "faster_rcnn",
        800,
    ),
]


class FlatYoloDataset(Dataset):
    def __init__(self, root: Path, max_images: int | None = None) -> None:
        self.root = root
        self.image_dir = root / "images"
        self.label_dir = root / "labels"
        self.image_paths = sorted(
            path
            for path in self.image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if max_images is not None:
            self.image_paths = self.image_paths[:max_images]
        if not self.image_paths:
            raise RuntimeError(f"No test images found under {self.image_dir}")

        missing = [
            path.name
            for path in self.image_paths
            if not (self.label_dir / f"{path.stem}.txt").exists()
        ]
        if missing:
            raise FileNotFoundError(f"Missing labels for {len(missing)} images: {missing[:3]}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def target(self, index: int) -> Dict[str, torch.Tensor]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = []
        labels = []
        label_path = self.label_dir / f"{image_path.stem}.txt"
        for line in label_path.read_text().splitlines():
            fields = line.split()
            if len(fields) < 5:
                continue
            class_id, cx, cy, box_width, box_height = map(float, fields[:5])
            x1 = max(0.0, (cx - box_width / 2.0) * width)
            y1 = max(0.0, (cy - box_height / 2.0) * height)
            x2 = min(float(width), (cx + box_width / 2.0) * width)
            y2 = min(float(height), (cy + box_height / 2.0) * height)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(class_id) + 1)
        return {
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor(index, dtype=torch.int64),
        }

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        with Image.open(image_path) as image:
            tensor = TF.to_tensor(image.convert("RGB"))
        return tensor, self.target(index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Unified benchmark for all retained welding defect detectors."
    )
    parser.add_argument(
        "--data-root",
        default="scripts/defect_detection/test/data",
        help="Folder containing images/ and labels/.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Fresh output directory. Default: test/runs/<timestamp>.",
    )
    parser.add_argument(
        "--methods",
        default="all",
        help="Comma-separated method keys or all.",
    )
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--faster-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ap-conf", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--max-det", type=int, default=300)
    parser.add_argument("--visualizations", type=int, default=12)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA AMP/FP16 where supported.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(f"cuda:{int(name.split(',')[0])}")


def selected_methods(value: str) -> list[MethodSpec]:
    if value == "all":
        return METHODS
    keys = {item.strip() for item in value.split(",") if item.strip()}
    known = {method.key for method in METHODS}
    unknown = sorted(keys - known)
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}. Available: {sorted(known)}")
    return [method for method in METHODS if method.key in keys]


def to_cpu_prediction(boxes, labels, scores) -> Dict[str, torch.Tensor]:
    return {
        "boxes": boxes.detach().float().cpu(),
        "labels": labels.detach().long().cpu(),
        "scores": scores.detach().float().cpu(),
    }


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024.0**2))


def run_yolo(
    spec: MethodSpec,
    dataset: FlatYoloDataset,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[Dict[str, torch.Tensor]], Dict[str, Any]]:
    checkpoint = ROOT_DIR / spec.checkpoint
    model = load_yolo_model(checkpoint)
    image_sources = [str(path) for path in dataset.image_paths]

    model.predict(
        source=image_sources[:1],
        imgsz=spec.eval_imgsz,
        conf=args.ap_conf,
        iou=args.nms_iou,
        max_det=args.max_det,
        device=args.device,
        half=args.half and device.type == "cuda",
        augment=spec.tta,
        verbose=False,
        save=False,
    )
    reset_peak_memory(device)
    timings = []
    results = None
    for _ in range(args.timing_repeats):
        synchronize(device)
        start = time.perf_counter()
        current_results = model.predict(
            source=image_sources,
            imgsz=spec.eval_imgsz,
            conf=args.ap_conf,
            iou=args.nms_iou,
            max_det=args.max_det,
            batch=args.batch,
            device=args.device,
            half=args.half and device.type == "cuda",
            augment=spec.tta,
            verbose=False,
            save=False,
            stream=False,
        )
        synchronize(device)
        timings.append(time.perf_counter() - start)
        if results is None:
            results = current_results
    elapsed = float(np.median(timings))

    predictions = []
    for result in results:
        predictions.append(
            to_cpu_prediction(
                result.boxes.xyxy,
                result.boxes.cls.long() + 1,
                result.boxes.conf,
            )
        )

    network = model.model
    modules = []
    for layer in network.model:
        name = layer.__class__.__name__
        if name not in modules:
            modules.append(name)
    info = {
        "parameters": int(sum(parameter.numel() for parameter in network.parameters())),
        "layers": len(network.model),
        "head": network.model[-1].__class__.__name__,
        "modules": modules,
        "latency_ms_per_image": elapsed / len(dataset) * 1000.0,
        "throughput_fps": len(dataset) / elapsed,
        "peak_memory_mb": peak_memory_mb(device),
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, info


def run_faster_rcnn(
    spec: MethodSpec,
    dataset: FlatYoloDataset,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[Dict[str, torch.Tensor]], Dict[str, Any]]:
    checkpoint = torch.load(ROOT_DIR / spec.checkpoint, map_location="cpu", weights_only=False)
    model = build_faster_rcnn_resnet50_fpn(num_classes=3, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    model.roi_heads.score_thresh = args.ap_conf
    model.roi_heads.detections_per_img = args.max_det
    model.to(device).eval()

    first_image, _ = dataset[0]
    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type,
        enabled=args.half and device.type == "cuda",
    ):
        model([first_image.to(device)])
    reset_peak_memory(device)

    loader = DataLoader(
        dataset,
        batch_size=args.faster_batch,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=detection_collate_fn,
        persistent_workers=args.workers > 0,
    )
    predictions = []
    timings = []
    with torch.inference_mode():
        for repeat in range(args.timing_repeats):
            current_predictions = []
            synchronize(device)
            start = time.perf_counter()
            for images, _ in loader:
                images = [image.to(device, non_blocking=True) for image in images]
                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=args.half and device.type == "cuda",
                ):
                    outputs = model(images)
                current_predictions.extend(
                    to_cpu_prediction(
                        output["boxes"],
                        output["labels"],
                        output["scores"],
                    )
                    for output in outputs
                )
            synchronize(device)
            timings.append(time.perf_counter() - start)
            if repeat == 0:
                predictions = current_predictions
    elapsed = float(np.median(timings))

    info = {
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "layers": 0,
        "head": "FastRCNNPredictor",
        "modules": ["ResNet50", "FPN", "RPN", "RoIAlign", "FastRCNNPredictor"],
        "latency_ms_per_image": elapsed / len(dataset) * 1000.0,
        "throughput_fps": len(dataset) / elapsed,
        "peak_memory_mb": peak_memory_mb(device),
        "best_epoch": int(checkpoint.get("epoch", -1)),
    }
    del model, checkpoint
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, info


def filter_class(
    entries: Sequence[Dict[str, torch.Tensor]],
    class_id: int,
    prediction: bool,
) -> list[Dict[str, torch.Tensor]]:
    filtered = []
    for entry in entries:
        mask = entry["labels"] == class_id
        item = {
            "boxes": entry["boxes"][mask],
            "labels": entry["labels"][mask],
        }
        if prediction:
            item["scores"] = entry["scores"][mask]
        filtered.append(item)
    return filtered


def enrich_metrics(
    predictions: Sequence[Dict[str, torch.Tensor]],
    targets: Sequence[Dict[str, torch.Tensor]],
    conf: float,
) -> Dict[str, Any]:
    metrics = compute_detection_metrics(
        predictions,
        targets,
        num_classes=len(CLASS_NAMES),
        score_threshold=conf,
    )
    metrics["f1"] = (
        2.0
        * metrics["precision"]
        * metrics["recall"]
        / max(metrics["precision"] + metrics["recall"], 1e-12)
    )
    per_class = {}
    for class_id, class_name in enumerate(CLASS_NAMES, start=1):
        pred_class = filter_class(predictions, class_id, prediction=True)
        target_class = filter_class(targets, class_id, prediction=False)
        precision, recall = _micro_precision_recall(
            pred_class,
            target_class,
            iou_threshold=0.5,
            score_threshold=conf,
        )
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        ap50 = _class_ap(predictions, targets, class_id, 0.5) or 0.0
        gt_count = sum(int((target["labels"] == class_id).sum()) for target in targets)
        pred_count = sum(
            int(
                (
                    (prediction["labels"] == class_id)
                    & (prediction["scores"] >= conf)
                ).sum()
            )
            for prediction in predictions
        )
        per_class[class_name] = {
            "ap50": float(ap50),
            "map50_95": float(metrics["per_class_map50_95"][str(class_id - 1)]),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "gt_instances": gt_count,
            "pred_instances": pred_count,
        }
    metrics["per_class"] = per_class
    metrics["gt_instances"] = sum(len(target["labels"]) for target in targets)
    metrics["pred_instances"] = sum(
        int((prediction["scores"] >= conf).sum()) for prediction in predictions
    )
    return metrics


def select_visualization_indices(
    targets: Sequence[Dict[str, torch.Tensor]],
    count: int,
) -> list[int]:
    selected: list[int] = []
    per_class = max(1, math.ceil(count / len(CLASS_NAMES)))
    for class_id in range(1, len(CLASS_NAMES) + 1):
        candidates = [
            index
            for index, target in enumerate(targets)
            if class_id in target["labels"].tolist()
        ]
        if candidates:
            positions = np.linspace(0, len(candidates) - 1, min(per_class, len(candidates)))
            for position in positions:
                index = candidates[int(round(position))]
                if index not in selected:
                    selected.append(index)
    for index in range(len(targets)):
        if len(selected) >= count:
            break
        if index not in selected:
            selected.append(index)
    return selected[:count]


def draw_boxes(
    image: np.ndarray,
    boxes: torch.Tensor,
    labels: torch.Tensor,
    scores: torch.Tensor | None,
    title: str,
) -> np.ndarray:
    canvas = image.copy()
    for index, (box, label) in enumerate(zip(boxes.tolist(), labels.tolist())):
        x1, y1, x2, y2 = [int(round(value)) for value in box]
        color = CLASS_COLORS.get(int(label), (255, 255, 255))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        class_name = CLASS_NAMES[int(label) - 1]
        text = class_name
        if scores is not None:
            text += f" {float(scores[index]):.2f}"
        (text_width, text_height), _ = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        text_y = max(text_height + 4, y1)
        cv2.rectangle(
            canvas,
            (x1, text_y - text_height - 4),
            (x1 + text_width + 4, text_y + 2),
            color,
            -1,
        )
        cv2.putText(
            canvas,
            text,
            (x1 + 2, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        title,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


def save_visualizations(
    spec: MethodSpec,
    dataset: FlatYoloDataset,
    targets: Sequence[Dict[str, torch.Tensor]],
    predictions: Sequence[Dict[str, torch.Tensor]],
    indices: Sequence[int],
    output_dir: Path,
    conf: float,
) -> list[Path]:
    method_dir = output_dir / "visualizations" / spec.key
    method_dir.mkdir(parents=True, exist_ok=True)
    output_paths = []

    for index in indices:
        image = cv2.imread(str(dataset.image_paths[index]), cv2.IMREAD_COLOR)
        if image is None:
            continue
        target = targets[index]
        prediction = predictions[index]
        keep = prediction["scores"] >= conf
        ground_truth = draw_boxes(
            image,
            target["boxes"],
            target["labels"],
            None,
            "Ground Truth",
        )
        predicted = draw_boxes(
            image,
            prediction["boxes"][keep],
            prediction["labels"][keep],
            prediction["scores"][keep],
            spec.label,
        )
        pair = np.concatenate([ground_truth, predicted], axis=1)
        output_path = method_dir / f"{index:03d}_{dataset.image_paths[index].stem}.jpg"
        cv2.imwrite(str(output_path), pair)
        output_paths.append(output_path)

    save_contact_sheet(output_paths, method_dir / "contact_sheet.jpg", spec.label)
    return output_paths


def save_contact_sheet(paths: Sequence[Path], output_path: Path, title: str) -> None:
    cells = []
    cell_width, cell_height = 560, 300
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        scale = min(cell_width / image.shape[1], cell_height / image.shape[0])
        resized = cv2.resize(
            image,
            (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))),
        )
        cell = np.full((cell_height, cell_width, 3), 245, dtype=np.uint8)
        y = (cell_height - resized.shape[0]) // 2
        x = (cell_width - resized.shape[1]) // 2
        cell[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
        cells.append(cell)
    if not cells:
        return

    columns = 2
    rows = math.ceil(len(cells) / columns)
    header = 45
    sheet = np.full((header + rows * cell_height, columns * cell_width, 3), 255, dtype=np.uint8)
    cv2.putText(
        sheet,
        title,
        (14, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )
    for index, cell in enumerate(cells):
        row, column = divmod(index, columns)
        y = header + row * cell_height
        x = column * cell_width
        sheet[y : y + cell_height, x : x + cell_width] = cell
    cv2.imwrite(str(output_path), sheet)


def write_summary_csv(results: Sequence[Dict[str, Any]], output_dir: Path) -> None:
    fields = [
        "rank",
        "key",
        "method",
        "map50_95",
        "map50",
        "precision",
        "recall",
        "f1",
        "latency_ms_per_image",
        "throughput_fps",
        "parameters",
        "peak_memory_mb",
        "eval_imgsz",
        "tta",
    ]
    ranked = sorted(results, key=lambda item: item["metrics"]["map50_95"], reverse=True)
    with (output_dir / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for rank, result in enumerate(ranked, start=1):
            metrics = result["metrics"]
            runtime = result["runtime"]
            writer.writerow(
                {
                    "rank": rank,
                    "key": result["spec"]["key"],
                    "method": result["spec"]["label"],
                    "map50_95": metrics["map50_95"],
                    "map50": metrics["map50"],
                    "precision": metrics["precision"],
                    "recall": metrics["recall"],
                    "f1": metrics["f1"],
                    "latency_ms_per_image": runtime["latency_ms_per_image"],
                    "throughput_fps": runtime["throughput_fps"],
                    "parameters": runtime["parameters"],
                    "peak_memory_mb": runtime["peak_memory_mb"],
                    "eval_imgsz": result["spec"]["eval_imgsz"],
                    "tta": result["spec"]["tta"],
                }
            )

    with (output_dir / "per_class_metrics.csv").open("w", newline="") as file:
        fields = [
            "method",
            "class",
            "ap50",
            "map50_95",
            "precision",
            "recall",
            "f1",
            "gt_instances",
            "pred_instances",
        ]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            for class_name, values in result["metrics"]["per_class"].items():
                writer.writerow(
                    {
                        "method": result["spec"]["label"],
                        "class": class_name,
                        **values,
                    }
                )


def save_figures(results: Sequence[Dict[str, Any]], output_dir: Path) -> None:
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    ranked = sorted(results, key=lambda item: item["metrics"]["map50_95"])
    labels = [result["spec"]["label"] for result in ranked]
    map95 = [result["metrics"]["map50_95"] for result in ranked]
    map50 = [result["metrics"]["map50"] for result in ranked]
    positions = np.arange(len(ranked))

    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(positions - 0.18, map95, height=0.34, label="mAP50-95", color="#2f6f9f")
    axis.barh(positions + 0.18, map50, height=0.34, label="mAP50", color="#77b5d9")
    axis.set_yticks(positions, labels)
    axis.set_xlabel("Average precision")
    axis.set_xlim(0, max(map50 + [0.5]) * 1.12)
    axis.grid(axis="x", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figure_dir / "overall_map.png", dpi=180)
    plt.close(fig)

    matrix = np.array(
        [
            [
                result["metrics"]["per_class"][class_name]["map50_95"]
                for class_name in CLASS_NAMES
            ]
            for result in results
        ]
    )
    fig, axis = plt.subplots(figsize=(10, max(5.5, len(results) * 0.46)))
    image = axis.imshow(
        matrix,
        cmap="YlGnBu",
        vmin=0.0,
        vmax=max(0.5, float(matrix.max())),
        aspect="auto",
    )
    axis.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    axis.set_yticks(range(len(results)), [result["spec"]["label"] for result in results])
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix[row, column]:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label="mAP50-95")
    fig.tight_layout()
    fig.savefig(figure_dir / "per_class_map.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 7))
    for result in results:
        runtime = result["runtime"]
        axis.scatter(
            runtime["latency_ms_per_image"],
            result["metrics"]["map50_95"],
            s=max(35.0, runtime["parameters"] / 250000.0),
            alpha=0.75,
        )
        axis.annotate(
            result["spec"]["label"],
            (runtime["latency_ms_per_image"], result["metrics"]["map50_95"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xlabel("Wall latency (ms/image)")
    axis.set_ylabel("mAP50-95")
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "accuracy_speed_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 7))
    for result in results:
        axis.scatter(
            result["metrics"]["recall"],
            result["metrics"]["precision"],
            s=60,
            alpha=0.8,
            label=result["spec"]["label"],
        )
    axis.set_xlabel("Recall at confidence threshold")
    axis.set_ylabel("Precision at confidence threshold")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(figure_dir / "precision_recall.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data_root = (ROOT_DIR / args.data_root).resolve()
    if args.output_dir:
        output_dir = (ROOT_DIR / args.output_dir).resolve()
    else:
        run_name = time.strftime("%Y%m%d_%H%M%S")
        output_dir = (
            ROOT_DIR / "scripts/defect_detection/test/runs" / run_name
        ).resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}. "
            "Choose a new --output-dir; existing results are never overwritten."
        )

    methods = selected_methods(args.methods)
    for spec in methods:
        checkpoint = ROOT_DIR / spec.checkpoint
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing checkpoint for {spec.label}: {checkpoint}"
            )

    dataset = FlatYoloDataset(data_root, max_images=args.max_images)
    targets = [dataset.target(index) for index in range(len(dataset))]
    indices = select_visualization_indices(targets, args.visualizations)
    device = resolve_device(args.device)

    output_dir.mkdir(parents=True)
    (output_dir / "metrics").mkdir()

    config = {
        "data_root": str(data_root),
        "output_dir": str(output_dir),
        "device": str(device),
        "batch": args.batch,
        "faster_batch": args.faster_batch,
        "confidence_threshold": args.conf,
        "ap_confidence_floor": args.ap_conf,
        "nms_iou": args.nms_iou,
        "max_det": args.max_det,
        "half": args.half,
        "timing_repeats": args.timing_repeats,
        "num_images": len(dataset),
        "visualization_indices": indices,
        "methods": [method.key for method in methods],
    }
    (output_dir / "benchmark_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False)
    )

    results = []
    for position, spec in enumerate(methods, start=1):
        print(f"[{position}/{len(methods)}] Evaluating {spec.label}")
        if spec.family == "yolo":
            predictions, runtime = run_yolo(spec, dataset, args, device)
        else:
            predictions, runtime = run_faster_rcnn(spec, dataset, args, device)

        metrics = enrich_metrics(predictions, targets, args.conf)
        result = {
            "spec": asdict(spec),
            "metrics": metrics,
            "runtime": runtime,
        }
        results.append(result)
        (output_dir / "metrics" / f"{spec.key}.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False, default=str)
        )
        save_visualizations(
            spec,
            dataset,
            targets,
            predictions,
            indices,
            output_dir,
            args.conf,
        )
        print(
            f"  mAP50-95={metrics['map50_95']:.4f}, "
            f"mAP50={metrics['map50']:.4f}, "
            f"latency={runtime['latency_ms_per_image']:.2f} ms/image"
        )

    (output_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str)
    )
    write_summary_csv(results, output_dir)
    save_figures(results, output_dir)
    print(f"Benchmark complete: {output_dir}")
    print(f"Metrics: {output_dir / 'summary.csv'}")
    print(f"Visualizations: {output_dir / 'visualizations'}")


if __name__ == "__main__":
    main()
