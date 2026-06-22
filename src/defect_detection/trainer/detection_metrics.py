from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import torch
from torchvision.ops import box_iou


def _interpolated_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    if recall.size == 0:
        return 0.0
    samples = np.linspace(0.0, 1.0, 101)
    values = [precision[recall >= level].max() if np.any(recall >= level) else 0.0 for level in samples]
    return float(np.mean(values))


def _class_ap(
    predictions: Sequence[Dict[str, torch.Tensor]],
    targets: Sequence[Dict[str, torch.Tensor]],
    class_id: int,
    iou_threshold: float,
) -> float | None:
    gt_by_image: Dict[int, torch.Tensor] = {}
    total_gt = 0
    candidates = []

    for image_id, (prediction, target) in enumerate(zip(predictions, targets)):
        gt_mask = target["labels"] == class_id
        gt_boxes = target["boxes"][gt_mask]
        gt_by_image[image_id] = gt_boxes
        total_gt += len(gt_boxes)

        pred_mask = prediction["labels"] == class_id
        for box, score in zip(prediction["boxes"][pred_mask], prediction["scores"][pred_mask]):
            candidates.append((float(score), image_id, box))

    if total_gt == 0:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    matched = {
        image_id: torch.zeros(len(boxes), dtype=torch.bool)
        for image_id, boxes in gt_by_image.items()
    }
    true_positives = np.zeros(len(candidates), dtype=np.float64)
    false_positives = np.zeros(len(candidates), dtype=np.float64)

    for index, (_, image_id, pred_box) in enumerate(candidates):
        gt_boxes = gt_by_image[image_id]
        if not len(gt_boxes):
            false_positives[index] = 1.0
            continue
        ious = box_iou(pred_box.unsqueeze(0), gt_boxes).squeeze(0)
        best_iou, best_index = ious.max(dim=0)
        if best_iou >= iou_threshold and not matched[image_id][best_index]:
            true_positives[index] = 1.0
            matched[image_id][best_index] = True
        else:
            false_positives[index] = 1.0

    tp_cumulative = np.cumsum(true_positives)
    fp_cumulative = np.cumsum(false_positives)
    recall = tp_cumulative / max(total_gt, 1)
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
    return _interpolated_ap(recall, precision)


def _micro_precision_recall(
    predictions: Sequence[Dict[str, torch.Tensor]],
    targets: Sequence[Dict[str, torch.Tensor]],
    iou_threshold: float,
    score_threshold: float,
) -> tuple[float, float]:
    tp = fp = fn = 0
    for prediction, target in zip(predictions, targets):
        keep = prediction["scores"] >= score_threshold
        boxes = prediction["boxes"][keep]
        labels = prediction["labels"][keep]
        scores = prediction["scores"][keep]
        order = scores.argsort(descending=True)
        boxes, labels = boxes[order], labels[order]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        matched = torch.zeros(len(gt_boxes), dtype=torch.bool)

        for box, label in zip(boxes, labels):
            eligible = (gt_labels == label) & ~matched
            indices = eligible.nonzero(as_tuple=False).flatten()
            if not len(indices):
                fp += 1
                continue
            ious = box_iou(box.unsqueeze(0), gt_boxes[indices]).squeeze(0)
            best_iou, local_index = ious.max(dim=0)
            if best_iou >= iou_threshold:
                tp += 1
                matched[indices[local_index]] = True
            else:
                fp += 1
        fn += int((~matched).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return float(precision), float(recall)


def compute_detection_metrics(
    predictions: Sequence[Dict[str, torch.Tensor]],
    targets: Sequence[Dict[str, torch.Tensor]],
    num_classes: int,
    score_threshold: float = 0.25,
    iou_thresholds: Iterable[float] = tuple(np.arange(0.5, 0.96, 0.05)),
) -> Dict[str, object]:
    thresholds = [float(value) for value in iou_thresholds]
    per_threshold = []
    per_class = {class_id: [] for class_id in range(1, num_classes + 1)}

    for threshold in thresholds:
        aps = []
        for class_id in range(1, num_classes + 1):
            ap = _class_ap(predictions, targets, class_id, threshold)
            if ap is not None:
                aps.append(ap)
                per_class[class_id].append(ap)
        per_threshold.append(float(np.mean(aps)) if aps else 0.0)

    precision, recall = _micro_precision_recall(
        predictions,
        targets,
        iou_threshold=0.5,
        score_threshold=score_threshold,
    )
    return {
        "precision": precision,
        "recall": recall,
        "map50": per_threshold[0] if per_threshold else 0.0,
        "map50_95": float(np.mean(per_threshold)) if per_threshold else 0.0,
        "score_threshold": score_threshold,
        "per_class_map50_95": {
            str(class_id - 1): float(np.mean(values)) if values else 0.0
            for class_id, values in per_class.items()
        },
    }
