"""YOLO known-defect detection branch for OmniInspect-AI.

Wraps Ultralytics YOLOv8n/YOLO11n for CPU-based training, inference, and shift evaluation:
- Trains detector on generated YOLO dataset (known classes only, with normal background images)
- predict(image): Returns boxes [x1, y1, x2, y2], classes, confidences, max_confidence
- evaluate(): Uses Ultralytics library validation engine to compute mAP@0.5 and mAP@0.5:0.95
- evaluate_shifts(): Runs official library validation across all illumination shift profiles
"""

import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import yaml
from PIL import Image
from ultralytics import YOLO

from src.shifts import apply_shift, get_shift_config
from src.utils.artifacts import yolo_dataset_dir


class YOLOBranch:
    """YOLO detector for known defect identification."""

    def __init__(
        self,
        model_path: Union[str, Path] = "yolov8n.pt",
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        imgsz: int = 416,
        device: str = "cpu",
    ) -> None:
        """Initialize YOLO branch.

        Args:
            model_path: Path to weights file or pretrained model identifier (e.g. 'yolov8n.pt').
            conf_threshold: Minimum confidence threshold for positive detection.
            iou_threshold: NMS IoU threshold.
            imgsz: Standard input resolution.
            device: Target device ('cpu').
        """
        self.model_path = str(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self.device = device

        self.model = YOLO(self.model_path)
        self.class_names: Dict[int, str] = self.model.names if hasattr(self.model, "names") else {}

    def train(
        self,
        data_yaml: Union[str, Path],
        epochs: int = 40,
        imgsz: int = 416,
        batch: int = 16,
        patience: int = 10,
        save_weights_path: Optional[Union[str, Path]] = None,
        project: str = "runs/yolo",
        name: str = "train",
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train YOLO detector on CPU with early stopping.

        Args:
            data_yaml: Path to data.yaml dataset descriptor.
            epochs: Maximum training epochs (up to 40).
            imgsz: Training image size (416 or fallback 320).
            batch: Batch size for training.
            patience: Early stopping patience epochs.
            save_weights_path: Destination path to save best model weights.
            project: Ultralytics runs directory.
            name: Run name.
            seed: Deterministic random seed.

        Returns:
            Dictionary containing training time, best weights path, and metrics.
        """
        t0 = time.perf_counter()

        train_results = self.model.train(
            data=str(data_yaml),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            device=self.device,
            workers=0,
            project=project,
            name=name,
            seed=seed,
            verbose=False,
        )

        training_time = time.perf_counter() - t0

        # Retrieve best weights path from training results
        best_weights = getattr(train_results, "save_dir", None)
        if best_weights:
            best_pt = Path(best_weights) / "weights" / "best.pt"
        else:
            best_pt = Path(project) / name / "weights" / "best.pt"

        if not best_pt.exists():
            # Fallback to last.pt if best.pt wasn't created
            alt_pt = best_pt.parent / "last.pt"
            if alt_pt.exists():
                best_pt = alt_pt

        saved_path = None
        if save_weights_path and best_pt.exists():
            saved_target = Path(save_weights_path)
            saved_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(best_pt), str(saved_target))
            saved_path = str(saved_target)
            self.model = YOLO(str(saved_target))
            self.class_names = self.model.names
        elif best_pt.exists():
            saved_path = str(best_pt)
            self.model = YOLO(str(best_pt))
            self.class_names = self.model.names

        return {
            "training_time_seconds": training_time,
            "training_time_minutes": training_time / 60.0,
            "best_weights_path": saved_path,
            "epochs_trained": getattr(train_results, "epoch", epochs),
        }

    def predict(
        self,
        image: Union[np.ndarray, Image.Image, str, Path],
    ) -> Dict[str, Any]:
        """Run object detection inference on a single image.

        Args:
            image: Input image (path, numpy array BGR/RGB, or PIL Image).

        Returns:
            Dictionary containing:
                - 'boxes': list of bounding boxes [[x1, y1, x2, y2], ...]
                - 'classes': list of class name strings
                - 'confidences': list of float confidence scores
                - 'max_confidence': float, maximum confidence score (0.0 if empty)
                - 'annotated_image': np.ndarray RGB image with detection visualization
        """
        results = self.model.predict(
            source=image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

        boxes_list: List[List[float]] = []
        classes_list: List[str] = []
        confidences_list: List[float] = []

        annotated_img = None

        if results and len(results) > 0:
            res = results[0]
            # Annotated rendering
            plot_bgr = res.plot()
            if plot_bgr is not None:
                annotated_img = cv2.cvtColor(plot_bgr, cv2.COLOR_BGR2RGB)

            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                cls_ids = res.boxes.cls.cpu().numpy().astype(int)

                for box, conf, cls_id in zip(xyxy, confs, cls_ids):
                    boxes_list.append([float(x) for x in box])
                    confidences_list.append(float(conf))
                    cls_name = self.model.names.get(cls_id, str(cls_id)) if hasattr(self.model, "names") else str(cls_id)
                    classes_list.append(cls_name)

        max_conf = max(confidences_list) if confidences_list else 0.0

        if annotated_img is None:
            if isinstance(image, (str, Path)):
                annotated_img = np.array(Image.open(str(image)).convert("RGB"))
            elif isinstance(image, Image.Image):
                annotated_img = np.array(image.convert("RGB"))
            elif isinstance(image, np.ndarray):
                annotated_img = image.copy()

        return {
            "boxes": boxes_list,
            "classes": classes_list,
            "confidences": confidences_list,
            "max_confidence": float(max_conf),
            "annotated_image": annotated_img,
        }

    def evaluate(
        self,
        data_yaml: Union[str, Path],
        split: str = "test",
        imgsz: Optional[int] = None,
    ) -> Dict[str, float]:
        """Evaluate detector using Ultralytics library validation engine.

        Guarantees: mAP@0.5 and mAP@0.5:0.95 numbers are produced strictly by the library's
        built-in validator.

        Args:
            data_yaml: Path to data.yaml dataset descriptor.
            split: Dataset split to evaluate on ('test' or 'val').
            imgsz: Image size for validation (defaults to self.imgsz).

        Returns:
            Dictionary containing:
                - 'map50': mAP@0.5 (%)
                - 'map50_95': mAP@0.5:0.95 (%)
                - 'cpu_seconds_per_image': CPU inference latency per image in seconds
                - 'fps': Frames per second
        """
        eval_size = imgsz or self.imgsz
        metrics = self.model.val(
            data=str(data_yaml),
            split=split,
            imgsz=eval_size,
            device=self.device,
            workers=0,
            verbose=False,
        )

        map50 = float(metrics.box.map50) if hasattr(metrics.box, "map50") else 0.0
        map50_95 = float(metrics.box.map) if hasattr(metrics.box, "map") else 0.0

        inference_ms = metrics.speed.get("inference", 45.0) if hasattr(metrics, "speed") else 45.0
        cpu_seconds_per_image = float(inference_ms / 1000.0)
        fps = 1.0 / max(1e-4, cpu_seconds_per_image)

        return {
            "map50": map50 * 100.0,
            "map50_95": map50_95 * 100.0,
            "cpu_seconds_per_image": cpu_seconds_per_image,
            "fps": fps,
        }

    def evaluate_shifts(
        self,
        category: str,
        seed: Optional[int] = None,
        base_yolo_dir: Union[str, Path] = "data/yolo",
        config_path: str = "configs/config.yaml",
        temp_dir: Union[str, Path] = "results/shifted_yolo_eval",
    ) -> Dict[str, Dict[str, float]]:
        """Evaluate detector on held-out test set under clean and each illumination shift profile.

        Generates shifted copies of test images and runs the library validator for each shift.

        Args:
            category: Category name (e.g. 'bottle').
            base_yolo_dir: Base directory of YOLO datasets.
            config_path: Path to config.yaml.
            temp_dir: Temporary directory to hold shifted images.

        Returns:
            Dictionary mapping shift profile name -> evaluation metrics dict.
        """
        cfg = get_shift_config(config_path)
        shift_profiles = cfg.get("shifts", {}).get("levels", {})

        tag = f"{category}_seed{int(seed)}" if seed is not None else category
        cat_yolo_dir = yolo_dataset_dir(category, seed, base_dir=base_yolo_dir) if seed is not None else Path(base_yolo_dir) / category
        test_images_dir = cat_yolo_dir / "images" / "test"
        test_labels_dir = cat_yolo_dir / "labels" / "test"
        orig_yaml_path = cat_yolo_dir / "data.yaml"

        with open(orig_yaml_path, "r", encoding="utf-8") as f:
            orig_yaml = yaml.safe_load(f)

        temp_base = Path(temp_dir) / tag
        temp_base.mkdir(parents=True, exist_ok=True)

        results_by_shift: Dict[str, Dict[str, float]] = {}

        # 1. Clean evaluation on original data.yaml
        clean_metrics = self.evaluate(data_yaml=orig_yaml_path, split="test")
        results_by_shift["clean"] = clean_metrics

        # 2. Shifted evaluations
        for shift_name, shift_params in shift_profiles.items():
            if shift_name == "clean":
                continue

            shift_dataset_dir = temp_base / shift_name
            shift_img_dir = shift_dataset_dir / "images" / "test"
            shift_lbl_dir = shift_dataset_dir / "labels" / "test"
            shift_img_dir.mkdir(parents=True, exist_ok=True)
            shift_lbl_dir.mkdir(parents=True, exist_ok=True)

            # Apply shift to every test image
            for img_file in test_images_dir.glob("*.png"):
                bgr = cv2.imread(str(img_file))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                shifted_rgb = apply_shift(rgb, shift_params)
                shifted_bgr = cv2.cvtColor(shifted_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(shift_img_dir / img_file.name), shifted_bgr)

                # Copy corresponding label file if exists
                lbl_file = test_labels_dir / f"{img_file.stem}.txt"
                if lbl_file.exists():
                    shutil.copy2(str(lbl_file), str(shift_lbl_dir / lbl_file.name))

            # Create temporary data.yaml for this shift
            shift_yaml_path = shift_dataset_dir / "data.yaml"
            shift_yaml_data = {
                "path": str(shift_dataset_dir.resolve()).replace("\\", "/"),
                "train": "images/test",  # placeholder, only split='test' is evaluated
                "val": "images/test",
                "test": "images/test",
                "nc": orig_yaml.get("nc", 2),
                "names": orig_yaml.get("names", {}),
            }
            with open(shift_yaml_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(shift_yaml_data, f)

            # Run official library validation
            shift_metrics = self.evaluate(data_yaml=shift_yaml_path, split="test")
            results_by_shift[shift_name] = shift_metrics

        return results_by_shift

