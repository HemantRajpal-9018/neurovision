"""Evaluation metrics for neurosymbolic vision tasks."""

from __future__ import annotations

from typing import Optional

import numpy as np


class MetricsCalculator:
    """Compute evaluation metrics for perception and reasoning tasks."""

    @staticmethod
    def accuracy(predictions: list, targets: list) -> float:
        """Compute classification accuracy."""
        if not predictions:
            return 0.0
        correct = sum(1 for p, t in zip(predictions, targets) if p == t)
        return correct / len(predictions)

    @staticmethod
    def iou(box1: list[float], box2: list[float]) -> float:
        """Compute Intersection over Union between two bounding boxes.

        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]

        Returns:
            IoU score in [0, 1].
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
        area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])
        union = area1 + area2 - intersection
        return intersection / max(union, 1e-6)

    @staticmethod
    def mean_iou(pred_boxes: list[list[float]], gt_boxes: list[list[float]]) -> float:
        """Compute mean IoU across matching box pairs."""
        if not pred_boxes or not gt_boxes:
            return 0.0
        ious = [MetricsCalculator.iou(p, g) for p, g in zip(pred_boxes, gt_boxes)]
        return float(np.mean(ious))

    @staticmethod
    def precision_recall_f1(
        predictions: list, targets: list, positive_label=1
    ) -> dict[str, float]:
        """Compute precision, recall, and F1 score.

        Args:
            predictions: Predicted labels.
            targets: Ground-truth labels.
            positive_label: The positive class label.

        Returns:
            Dict with 'precision', 'recall', 'f1'.
        """
        tp = sum(1 for p, t in zip(predictions, targets) if p == positive_label and t == positive_label)
        fp = sum(1 for p, t in zip(predictions, targets) if p == positive_label and t != positive_label)
        fn = sum(1 for p, t in zip(predictions, targets) if p != positive_label and t == positive_label)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)
        return {"precision": precision, "recall": recall, "f1": f1}

    @staticmethod
    def mean_average_precision(
        all_pred_boxes: list[list[list[float]]],
        all_gt_boxes: list[list[list[float]]],
        iou_threshold: float = 0.5,
    ) -> float:
        """Compute mAP for object detection.

        Simplified single-class mAP calculation.

        Args:
            all_pred_boxes: List of prediction box lists per image.
            all_gt_boxes: List of ground-truth box lists per image.
            iou_threshold: IoU threshold for matching.

        Returns:
            mAP score.
        """
        all_tp = []
        all_scores = []
        total_gt = 0

        for pred_boxes, gt_boxes in zip(all_pred_boxes, all_gt_boxes):
            total_gt += len(gt_boxes)
            matched = set()
            for pred in pred_boxes:
                best_iou = 0.0
                best_gt_idx = -1
                for gt_idx, gt in enumerate(gt_boxes):
                    if gt_idx in matched:
                        continue
                    curr_iou = MetricsCalculator.iou(pred[:4], gt[:4])
                    if curr_iou > best_iou:
                        best_iou = curr_iou
                        best_gt_idx = gt_idx
                if best_iou >= iou_threshold and best_gt_idx >= 0:
                    all_tp.append(1)
                    matched.add(best_gt_idx)
                else:
                    all_tp.append(0)
                all_scores.append(pred[4] if len(pred) > 4 else 1.0)

        if not all_tp or total_gt == 0:
            return 0.0

        # Sort by confidence
        sorted_indices = np.argsort(-np.array(all_scores))
        tp_sorted = np.array(all_tp)[sorted_indices]
        cum_tp = np.cumsum(tp_sorted)
        cum_fp = np.cumsum(1 - tp_sorted)

        recalls = cum_tp / total_gt
        precisions = cum_tp / (cum_tp + cum_fp)

        # 11-point interpolation
        ap = 0.0
        for t in np.arange(0, 1.1, 0.1):
            prec_at_recall = precisions[recalls >= t]
            if len(prec_at_recall) > 0:
                ap += prec_at_recall.max() / 11
        return float(ap)

    @staticmethod
    def symbolic_consistency(
        predictions: list[dict],
        constraints: list[dict],
    ) -> float:
        """Measure how consistent predictions are with symbolic constraints.

        Args:
            predictions: List of prediction dicts.
            constraints: List of constraint dicts with 'type' and 'check' keys.

        Returns:
            Consistency score in [0, 1].
        """
        if not constraints:
            return 1.0
        satisfied = 0
        for constraint in constraints:
            check_fn = constraint.get("check")
            if callable(check_fn) and check_fn(predictions):
                satisfied += 1
        return satisfied / len(constraints)

    @staticmethod
    def scene_graph_metrics(
        pred_triples: list[tuple[str, str, str]],
        gt_triples: list[tuple[str, str, str]],
    ) -> dict[str, float]:
        """Compute scene graph evaluation metrics.

        Args:
            pred_triples: Predicted (subject, predicate, object) triples.
            gt_triples: Ground-truth triples.

        Returns:
            Dict with recall@K metrics.
        """
        pred_set = set(pred_triples)
        gt_set = set(gt_triples)

        if not gt_set:
            return {"recall": 0.0, "precision": 0.0, "f1": 0.0}

        matched = pred_set & gt_set
        recall = len(matched) / len(gt_set)
        precision = len(matched) / max(len(pred_set), 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)

        return {"recall": recall, "precision": precision, "f1": f1}
