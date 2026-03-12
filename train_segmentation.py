"""
YOLOv8 Segmentation Model Training Script
Train custom segmentation model for football/futsal analysis
"""

import os
import sys
import threading
from pathlib import Path
from typing import Optional
from ultralytics import YOLO
import yaml


def _download_with_tqdm(url: str, dest: Path) -> Optional[Path]:
    """Download a file with tqdm progress bar. Returns dest on success, else None."""
    try:
        import urllib.request
        from tqdm import tqdm
    except Exception as exc:  # pragma: no cover - optional
        print(f"[WARN] tqdm/urllib unavailable ({exc}); skipping manual download")
        return None

    try:
        with urllib.request.urlopen(url) as response:
            total = response.length or 0
            chunk_size = 8192
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    bar.update(len(chunk))
        return dest
    except Exception as exc:  # pragma: no cover - network issues
        print(f"[WARN] Manual download failed: {exc}")
        return None


def resolve_pretrained(model_name: str) -> str:
    """Prefer local weights; if missing or too small, download with progress into torch hub cache."""
    min_size = 20_000_000  # bytes, sanity check for corrupted tiny files

    local_path = Path(__file__).parent / model_name
    if local_path.exists() and local_path.stat().st_size >= min_size:
        print(f"[MODEL] Using local weights: {local_path}")
        return str(local_path)
    elif local_path.exists():
        print(f"[WARN] Local weights too small ({local_path.stat().st_size} bytes); re-downloading")

    cache_path = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / model_name
    if cache_path.exists() and cache_path.stat().st_size >= min_size:
        print(f"[MODEL] Using cached weights: {cache_path}")
        return str(cache_path)
    elif cache_path.exists():
        print(f"[WARN] Cached weights too small ({cache_path.stat().st_size} bytes); re-downloading")

    url = f"https://github.com/ultralytics/assets/releases/download/v0.0.0/{model_name}"
    print(f"[MODEL] Local copy not found; downloading with progress...\n       {url}")
    downloaded = _download_with_tqdm(url, cache_path)
    if downloaded and downloaded.exists() and downloaded.stat().st_size >= min_size:
        print(f"[MODEL] Downloaded to: {downloaded}")
        return str(downloaded)

    # Fallback to letting YOLO handle download
    print("[WARN] Falling back to YOLO auto-download (no progress bar).")
    return model_name
import shutil
import json
import cv2
import numpy as np

def convert_coco_to_yolo(coco_dataset_path, output_path):
    """
    Convert COCO segmentation format to YOLO segmentation format
    
    COCO format:
    - images/
    - annotations/_annotations.coco.json
    
    YOLO format:
    - images/train/
    - images/val/
    - labels/train/
    - labels/val/
    """
    print("="*60)
    print("COCO TO YOLO CONVERSION")
    print("="*60)
    
    coco_path = Path(coco_dataset_path)
    output_path = Path(output_path)
    
    # Find annotations file
    annotations_files = list(coco_path.rglob("*.json"))
    if not annotations_files:
        print("[ERROR] No JSON annotation files found!")
        return False
    
    print(f"[FOUND] {len(annotations_files)} annotation file(s)")
    
    # Process each split (train, valid, test)
    for ann_file in annotations_files:
        # Get split name from parent folder name
        parent_folder = ann_file.parent.name.lower()
        if "train" in parent_folder:
            split_name = "train"
        elif "valid" in parent_folder or "val" in parent_folder:
            split_name = "val"
        else:
            split_name = "test"
        
        print(f"\n[PROCESSING] {ann_file.parent.name}/{ann_file.name} -> {split_name}")
        
        # Load COCO annotations
        with open(ann_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create output directories
        images_out = output_path / "images" / split_name
        labels_out = output_path / "labels" / split_name
        images_out.mkdir(parents=True, exist_ok=True)
        labels_out.mkdir(parents=True, exist_ok=True)
        
        # Create category mapping and drop unwanted classes (keep only ball/goal/player)
        allowed = ["ball", "goal", "player"]
        categories_filtered = []
        for cat in coco_data['categories']:
            name_lower = cat['name'].lower()
            if name_lower in allowed:
                categories_filtered.append(cat)

        categories = {cat['id']: cat['name'] for cat in categories_filtered}
        # Preserve allowed order for consistent class ids
        ordered = []
        for target in allowed:
            ordered.extend([c for c in categories_filtered if c['name'].lower() == target])
        category_id_map = {cat['id']: idx for idx, cat in enumerate(ordered)}

        print(f"[CATEGORIES] {len(categories)} classes (filtered): {list(categories.values())}")
        
        # Create image id to filename mapping
        images_dict = {img['id']: img['file_name'] for img in coco_data['images']}
        image_sizes = {img['id']: (img['width'], img['height']) for img in coco_data['images']}
        
        # Process annotations
        annotations_by_image = {}
        for ann in coco_data['annotations']:
            image_id = ann['image_id']
            if image_id not in annotations_by_image:
                annotations_by_image[image_id] = []
            annotations_by_image[image_id].append(ann)
        
        # Convert each image's annotations
        converted_count = 0
        for image_id, anns in annotations_by_image.items():
            if image_id not in images_dict:
                continue
            
            filename = images_dict[image_id]
            img_width, img_height = image_sizes[image_id]
            
            # Find source image
            source_images = list(coco_path.rglob(filename))
            if not source_images:
                print(f"[WARN] Image not found: {filename}")
                continue
            
            source_image = source_images[0]
            
            # Copy image
            dest_image = images_out / filename
            shutil.copy2(source_image, dest_image)
            
            # Create label file
            label_filename = dest_image.stem + ".txt"
            label_file = labels_out / label_filename
            
            # Write YOLO format labels
            with open(label_file, 'w') as f:
                for ann in anns:
                    # Get class id
                    category_id = ann['category_id']
                    if category_id not in category_id_map:
                        continue  # skip unwanted classes
                    class_id = category_id_map[category_id]
                    
                    # Get segmentation polygon
                    if 'segmentation' not in ann or not ann['segmentation']:
                        continue
                    
                    # COCO segmentation can be polygon or RLE
                    segmentation = ann['segmentation']
                    if isinstance(segmentation, list):
                        # Polygon format
                        for seg in segmentation:
                            if len(seg) < 6:  # Need at least 3 points (6 coordinates)
                                continue
                            
                            # Normalize coordinates
                            normalized_coords = []
                            for i in range(0, len(seg), 2):
                                x = seg[i] / img_width
                                y = seg[i + 1] / img_height
                                # Clip to [0, 1]
                                x = max(0, min(1, x))
                                y = max(0, min(1, y))
                                normalized_coords.append(f"{x:.6f}")
                                normalized_coords.append(f"{y:.6f}")
                            
                            # Write: class_id x1 y1 x2 y2 x3 y3 ...
                            line = f"{class_id} " + " ".join(normalized_coords)
                            f.write(line + "\n")
            
            converted_count += 1
        
        print(f"[SUCCESS] Converted {converted_count} images to YOLO format")
    
    # Save category names for reference
    class_names = [categories[cat_id] for cat_id in sorted(category_id_map.keys())]
    
    print(f"\n[CLASSES] Class names in order:")
    for idx, name in enumerate(class_names):
        print(f"  {idx}: {name}")
    
    return class_names


def create_data_yaml(output_path, class_names):
    """Create data.yaml configuration file for YOLOv8"""
    output_path = Path(output_path)
    
    # Create data.yaml
    data_yaml = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test' if (output_path / 'images' / 'test').exists() else 'images/val',
        'nc': len(class_names),
        'names': class_names
    }
    
    yaml_path = output_path / 'data.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"\n[CREATED] {yaml_path}")
    print(f"[CONFIG] {len(class_names)} classes: {class_names}")
    
    return yaml_path


def resolve_yaml_path(path_like) -> Path:
    """Resolve a user-provided path to a concrete data.yaml file."""
    p = Path(path_like)
    if p.is_dir():
        p = p / "data.yaml"
    return p


def train_segmentation_model(
    data_yaml_path,
    epochs=100,
    batch_size=16,
    img_size=640,
    model_size='n',
    pretrained_path: Optional[str] = None,
    project_dir: Optional[Path] = None,
    run_name: str = 'football_segmentation',
):
    """
    Train YOLOv8 segmentation model
    
    Args:
        data_yaml_path: Path to data.yaml
        epochs: Number of training epochs
        batch_size: Batch size
        img_size: Input image size
        model_size: Model size ('n', 's', 'm', 'l', 'x')
    """
    print("\n" + "="*60)
    print("YOLOV8 SEGMENTATION TRAINING")
    print("="*60)
    
    project_dir = Path(project_dir) if project_dir else Path('runs/segment')
    # Load pretrained model (custom path wins)
    if pretrained_path:
        resolved_model = str(Path(pretrained_path))
        print(f"[MODEL] Using custom weights: {resolved_model}")
    else:
        model_name = f"yolov8{model_size}-seg.pt"
        resolved_model = resolve_pretrained(model_name)
    print(f"[MODEL] Loading {resolved_model} (pretrained)")
    model = YOLO(resolved_model)
    
    # Auto-detect device
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Training parameters
    print(f"\n[PARAMS]")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    print(f"  Data: {data_yaml_path}")
    print(f"  Device: {device.upper()}")
    if device == 'cpu':
        print(f"  [WARNING] CUDA not available - training on CPU will be VERY slow!")
    
    print(f"\n[START] Training started...\n")
    
    # Train
    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=20,  # Early stopping patience
        save=True,
        device=device,
        workers=4,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer='Adam',
        verbose=True,
        seed=0,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=False,
        mosaic=0.0,
        close_mosaic=0,
        resume=False,
        amp=True,
        fraction=1.0,
        profile=False,
        overlap_mask=True,
        mask_ratio=4,
        dropout=0.05,
        warmup_epochs=3.0,
        val=True,
        plots=True,
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"[RESULTS] Best model saved at: runs/segment/football_segmentation/weights/best.pt")
    print(f"[RESULTS] Last model saved at: runs/segment/football_segmentation/weights/last.pt")
    
    # Validate only if the best checkpoint exists under current working dir
    best_ckpt = Path(project_dir) / run_name / 'weights' / 'best.pt'
    if best_ckpt.exists():
        print("\n[VALIDATION] Running validation on best model...")
        best_model = YOLO(best_ckpt)
        metrics = best_model.val()

        print(f"\n[METRICS]")
        print(f"  mAP50: {metrics.seg.map50:.4f}")
        print(f"  mAP50-95: {metrics.seg.map:.4f}")

        return best_model

    print("\n[WARN] best.pt not found in working directory; skipping validation step.")
    return None


def train_detection_model(
    data_yaml_path,
    epochs=100,
    batch_size=16,
    img_size=640,
    model_size='n',
    pretrained_path: Optional[str] = None,
    project_dir: Optional[Path] = None,
    run_name: str = 'football_detection',
):
    """Train YOLOv8 detection model (bounding boxes only)."""
    print("\n" + "="*60)
    print("YOLOV8 DETECTION TRAINING")
    print("="*60)

    project_dir = Path(project_dir) if project_dir else Path('runs/detect')

    if pretrained_path:
        resolved_model = str(Path(pretrained_path))
        print(f"[MODEL] Using custom weights: {resolved_model}")
    else:
        model_name = f"yolov8{model_size}.pt"
        resolved_model = resolve_pretrained(model_name)
    print(f"[MODEL] Loading {resolved_model} (pretrained)")
    model = YOLO(resolved_model)

    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"\n[PARAMS]")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Image size: {img_size}")
    print(f"  Data: {data_yaml_path}")
    print(f"  Device: {device.upper()}")
    if device == 'cpu':
        print("  [WARNING] CUDA not available - training on CPU will be VERY slow!")

    print(f"\n[START] Training started...\n")

    results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=20,
        save=True,
        device=device,
        workers=4,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        optimizer='Adam',
        verbose=True,
        seed=0,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=False,
        mosaic=0.0,
        close_mosaic=0,
        resume=False,
        amp=True,
        fraction=1.0,
        profile=False,
        val=True,
        plots=True,
    )

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"[RESULTS] Best model saved at: runs/detect/football_detection/weights/best.pt")
    print(f"[RESULTS] Last model saved at: runs/detect/football_detection/weights/last.pt")

    best_ckpt = Path(project_dir) / run_name / 'weights' / 'best.pt'
    if best_ckpt.exists():
        print("\n[VALIDATION] Running validation on best model...")
        best_model = YOLO(best_ckpt)
        metrics = best_model.val()

        try:
            print(f"\n[METRICS]")
            print(f"  mAP50: {metrics.box.map50:.4f}")
            print(f"  mAP50-95: {metrics.box.map:.4f}")
        except Exception:
            pass

        return best_model

    print("\n[WARN] best.pt not found in working directory; skipping validation step.")
    return None


def run_pipeline(coco_dataset_path, output_path, model_size='n', epochs=100, batch_size=16, img_size=640):
    print("="*60)
    print("FOOTBALL SEGMENTATION MODEL TRAINING")
    print("="*60)

    print(f"\n[CONFIG]")
    print(f"  COCO Dataset: {coco_dataset_path}")
    print(f"  Output Path: {output_path}")
    print(f"  Model Size: YOLOv8{model_size}-seg")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {img_size}x{img_size}")

    if not Path(coco_dataset_path).exists():
        print(f"[ERROR] Dataset not found at: {coco_dataset_path}")
        return

    # Step 1: Convert COCO to YOLO format
    print("\n" + "="*60)
    print("STEP 1: DATASET CONVERSION")
    print("="*60)

    class_names = convert_coco_to_yolo(coco_dataset_path, output_path)
    if not class_names:
        print("[ERROR] Conversion failed!")
        return

    # Step 2: Create data.yaml
    print("\n" + "="*60)
    print("STEP 2: CREATE CONFIGURATION")
    print("="*60)

    data_yaml_path = create_data_yaml(output_path, class_names)

    # Step 3: Train model
    print("\n" + "="*60)
    print("STEP 3: TRAIN MODEL")
    print("="*60)

    train_segmentation_model(
        data_yaml_path=data_yaml_path,
        epochs=epochs,
        batch_size=batch_size,
        img_size=img_size,
        model_size=model_size
    )

    # Step 4: Copy best model to project root
    print("\n" + "="*60)
    print("STEP 4: EXPORT MODEL")
    print("="*60)

    best_model_path = Path('runs/segment/football_segmentation/weights/best.pt')
    if best_model_path.exists():
        dest_path = Path(__file__).parent / "best_segmentation.pt"
        shutil.copy2(best_model_path, dest_path)
        print(f"[SUCCESS] Model copied to: {dest_path}")
        print(f"\n[USAGE] Update main.py to use this model:")
        print(f"  model_path = 'best_segmentation.pt'")
    else:
        roaming_runs = Path.home() / "AppData" / "Roaming" / "StabilityMatrix" / "Packages" / "Stable Diffusion WebUI Forge" / "runs" / "segment" / "runs" / "segment" / "football_segmentation" / "weights"
        print(f"[WARN] best.pt not found at {best_model_path}")
        print(f"[HINT] Check if it was saved under: {roaming_runs}")

    print("\n" + "="*60)
    print("ALL STEPS COMPLETED!")
    print("="*60)
    print(f"\n[NEXT STEPS]")
    print(f"  1. Check training results in: runs/segment/football_segmentation/")
    print(f"  2. View training plots and metrics")
    print(f"  3. Test model with main.py using local model mode")
    print(f"  4. If results are good, use best_segmentation.pt")
    print(f"  5. If results need improvement, adjust EPOCHS or MODEL_SIZE and retrain")


def run_segmentation_pipeline_from_yaml(
    data_yaml_path,
    model_size='n',
    epochs=100,
    batch_size=16,
    img_size=640,
    pretrained_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    run_name: str = 'football_segmentation',
):
    print("="*60)
    print("FOOTBALL SEGMENTATION TRAINING (YOLO FORMAT)")
    print("="*60)

    print(f"\n[CONFIG]")
    print(f"  data.yaml: {data_yaml_path}")
    print(f"  Model Size: YOLOv8{model_size}-seg")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {img_size}x{img_size}")

    data_path = resolve_yaml_path(data_yaml_path)
    if not data_path.exists():
        print(f"[ERROR] data.yaml not found at: {data_path}")
        return

    project_dir = Path(output_dir) if output_dir else Path('runs/segment')

    train_segmentation_model(
        data_yaml_path=data_path,
        epochs=epochs,
        batch_size=batch_size,
        img_size=img_size,
        model_size=model_size,
        pretrained_path=pretrained_path,
        project_dir=project_dir,
        run_name=run_name,
    )

    best_model_path = project_dir / run_name / 'weights' / 'best.pt'
    if best_model_path.exists():
        dest_path = project_dir / 'best.pt'
        shutil.copy2(best_model_path, dest_path)
        print(f"[SUCCESS] Model copied to: {dest_path}")
    else:
        print(f"[WARN] best.pt not found at {best_model_path}")

    print("\n" + "="*60)
    print("ALL STEPS COMPLETED!")
    print("="*60)


def run_detection_pipeline(
    data_yaml_path,
    model_size='n',
    epochs=100,
    batch_size=16,
    img_size=640,
    pretrained_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    run_name: str = 'football_detection',
):
    print("="*60)
    print("FOOTBALL DETECTION MODEL TRAINING")
    print("="*60)

    print(f"\n[CONFIG]")
    print(f"  data.yaml: {data_yaml_path}")
    print(f"  Model Size: YOLOv8{model_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Image Size: {img_size}x{img_size}")

    data_path = resolve_yaml_path(data_yaml_path)
    if not data_path.exists():
        print(f"[ERROR] data.yaml not found at: {data_path}")
        return

    project_dir = Path(output_dir) if output_dir else Path('runs/detect')

    train_detection_model(
        data_yaml_path=data_path,
        epochs=epochs,
        batch_size=batch_size,
        img_size=img_size,
        model_size=model_size,
        pretrained_path=pretrained_path,
        project_dir=project_dir,
        run_name=run_name,
    )

    best_model_path = project_dir / run_name / 'weights' / 'best.pt'
    if best_model_path.exists():
        dest_path = project_dir / 'best.pt'
        shutil.copy2(best_model_path, dest_path)
        print(f"[SUCCESS] Model copied to: {dest_path}")
        print(f"\n[USAGE] Update main.py to use this model:")
        print(f"  model_path = 'best_detection.pt'")
    else:
        print(f"[WARN] best.pt not found at {best_model_path}")

    print("\n" + "="*60)
    print("ALL STEPS COMPLETED!")
    print("="*60)
    print(f"\n[NEXT STEPS]")
    print(f"  1. Check training results in: runs/detect/football_detection/")
    print(f"  2. View training plots and metrics")
    print(f"  3. Test model with main.py using local model mode")
    print(f"  4. If results are good, use best_detection.pt")
    print(f"  5. If results need improvement, adjust EPOCHS or MODEL_SIZE and retrain")


def launch_ui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Training UI (Detection / Segmentation)")
    root.geometry("560x420")

    notebook = ttk.Notebook(root)
    det_frame = ttk.Frame(notebook)
    seg_frame = ttk.Frame(notebook)
    notebook.add(det_frame, text="Detection (Boxes)")
    notebook.add(seg_frame, text="Segmentation (Masks)")
    notebook.pack(fill="both", expand=True, padx=6, pady=6)

    data_yaml_var = tk.StringVar(value=str(Path(__file__).parent / "dataset_yolo" / "data.yaml"))
    model_path_var = tk.StringVar(value="yolov8n.pt")
    save_dir_var = tk.StringVar(value=str(Path("runs/detect")))
    run_name_var = tk.StringVar(value="football_detection")
    size_var = tk.StringVar(value="n")
    epochs_var = tk.StringVar(value="100")
    batch_var = tk.StringVar(value="16")
    img_var = tk.StringVar(value="640")
    status_var = tk.StringVar(value="Idle")

    seg_yaml_default = Path(r"C:/Users/ceyhu/Downloads/nfnfnf.v1i.yolov8") / "data.yaml"
    seg_yaml_var = tk.StringVar(value=str(seg_yaml_default))
    seg_model_path_var = tk.StringVar(value="yolov8n-seg.pt")
    seg_save_dir_var = tk.StringVar(value=str(Path("runs/segment")))
    seg_run_name_var = tk.StringVar(value="football_segmentation")
    seg_size_var = tk.StringVar(value="n")
    seg_epochs_var = tk.StringVar(value="100")
    seg_batch_var = tk.StringVar(value="16")
    seg_img_var = tk.StringVar(value="640")
    seg_status_var = tk.StringVar(value="Idle")

    def pick_yaml():
        path = filedialog.askopenfilename(title="Select data.yaml", filetypes=[("YAML", "*.yaml"), ("All files", "*.*")])
        if path:
            data_yaml_var.set(path)

    def pick_model():
        path = filedialog.askopenfilename(title="Select base model (.pt)", filetypes=[("PyTorch", "*.pt"), ("All files", "*.*")])
        if path:
            model_path_var.set(path)

    def pick_save_dir():
        path = filedialog.askdirectory(title="Select save folder for outputs")
        if path:
            save_dir_var.set(path)

    def pick_seg_yaml():
        path = filedialog.askopenfilename(title="Select segmentation data.yaml", filetypes=[("YAML", "*.yaml"), ("All files", "*.*")])
        if path:
            seg_yaml_var.set(path)

    def pick_seg_model():
        path = filedialog.askopenfilename(title="Select seg base model (.pt)", filetypes=[("PyTorch", "*.pt"), ("All files", "*.*")])
        if path:
            seg_model_path_var.set(path)

    def pick_seg_save_dir():
        path = filedialog.askdirectory(title="Select save folder for outputs")
        if path:
            seg_save_dir_var.set(path)

    def start_train():
        try:
            yaml_path = data_yaml_var.get().strip()
            model_size = size_var.get().strip() or 'n'
            epochs = int(epochs_var.get())
            batch = int(batch_var.get())
            img = int(img_var.get())
            model_path = model_path_var.get().strip() or None
            save_dir = save_dir_var.get().strip() or None
            run_name = run_name_var.get().strip() or 'football_detection'
        except Exception:
            messagebox.showerror("Error", "Invalid numeric values")
            return
        status_var.set("Running...")

        def worker():
            try:
                run_detection_pipeline(
                    yaml_path,
                    model_size=model_size,
                    epochs=epochs,
                    batch_size=batch,
                    img_size=img,
                    pretrained_path=model_path,
                    output_dir=save_dir,
                    run_name=run_name,
                )
                status_var.set("Done")
            except Exception as e:
                status_var.set(f"Error: {e}")
        threading.Thread(target=worker, daemon=True).start()

    def start_seg_train():
        try:
            yaml_path = seg_yaml_var.get().strip()
            model_size = seg_size_var.get().strip() or 'n'
            epochs = int(seg_epochs_var.get())
            batch = int(seg_batch_var.get())
            img = int(seg_img_var.get())
            model_path = seg_model_path_var.get().strip() or None
            save_dir = seg_save_dir_var.get().strip() or None
            run_name = seg_run_name_var.get().strip() or 'football_segmentation'
        except Exception:
            messagebox.showerror("Error", "Invalid numeric values")
            return
        seg_status_var.set("Running...")

        def worker():
            try:
                run_segmentation_pipeline_from_yaml(
                    yaml_path,
                    model_size=model_size,
                    epochs=epochs,
                    batch_size=batch,
                    img_size=img,
                    pretrained_path=model_path,
                    output_dir=save_dir,
                    run_name=run_name,
                )
                seg_status_var.set("Done")
            except Exception as e:
                seg_status_var.set(f"Error: {e}")
        threading.Thread(target=worker, daemon=True).start()

    pad = {"padx": 10, "pady": 5, "sticky": "ew"}

    det_frame.columnconfigure(1, weight=1)
    tk.Label(det_frame, text="data.yaml").grid(row=0, column=0, **pad)
    tk.Entry(det_frame, textvariable=data_yaml_var).grid(row=0, column=1, **pad)
    tk.Button(det_frame, text="Browse", command=pick_yaml).grid(row=0, column=2, padx=10, pady=5)

    tk.Label(det_frame, text="Base model (.pt)").grid(row=1, column=0, **pad)
    tk.Entry(det_frame, textvariable=model_path_var).grid(row=1, column=1, **pad)
    tk.Button(det_frame, text="Browse", command=pick_model).grid(row=1, column=2, padx=10, pady=5)

    tk.Label(det_frame, text="Save dir").grid(row=2, column=0, **pad)
    tk.Entry(det_frame, textvariable=save_dir_var).grid(row=2, column=1, **pad)
    tk.Button(det_frame, text="Browse", command=pick_save_dir).grid(row=2, column=2, padx=10, pady=5)

    tk.Label(det_frame, text="Run name").grid(row=3, column=0, **pad)
    tk.Entry(det_frame, textvariable=run_name_var).grid(row=3, column=1, columnspan=2, **pad)

    tk.Label(det_frame, text="Model size (n/s/m/l/x)").grid(row=4, column=0, **pad)
    tk.Entry(det_frame, textvariable=size_var).grid(row=4, column=1, columnspan=2, **pad)

    tk.Label(det_frame, text="Epochs").grid(row=5, column=0, **pad)
    tk.Entry(det_frame, textvariable=epochs_var).grid(row=5, column=1, columnspan=2, **pad)

    tk.Label(det_frame, text="Batch").grid(row=6, column=0, **pad)
    tk.Entry(det_frame, textvariable=batch_var).grid(row=6, column=1, columnspan=2, **pad)

    tk.Label(det_frame, text="Img size").grid(row=7, column=0, **pad)
    tk.Entry(det_frame, textvariable=img_var).grid(row=7, column=1, columnspan=2, **pad)

    tk.Button(det_frame, text="Start Training", command=start_train, bg="#4caf50", fg="white").grid(row=8, column=0, columnspan=3, padx=10, pady=10, sticky="ew")
    tk.Label(det_frame, textvariable=status_var, fg="blue").grid(row=9, column=0, columnspan=3, **pad)

    seg_frame.columnconfigure(1, weight=1)
    tk.Label(seg_frame, text="data.yaml (seg)").grid(row=0, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_yaml_var).grid(row=0, column=1, **pad)
    tk.Button(seg_frame, text="Browse", command=pick_seg_yaml).grid(row=0, column=2, padx=10, pady=5)

    tk.Label(seg_frame, text="Base model (.pt)").grid(row=1, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_model_path_var).grid(row=1, column=1, **pad)
    tk.Button(seg_frame, text="Browse", command=pick_seg_model).grid(row=1, column=2, padx=10, pady=5)

    tk.Label(seg_frame, text="Save dir").grid(row=2, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_save_dir_var).grid(row=2, column=1, **pad)
    tk.Button(seg_frame, text="Browse", command=pick_seg_save_dir).grid(row=2, column=2, padx=10, pady=5)

    tk.Label(seg_frame, text="Run name").grid(row=3, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_run_name_var).grid(row=3, column=1, columnspan=2, **pad)

    tk.Label(seg_frame, text="Model size (n/s/m/l/x)").grid(row=4, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_size_var).grid(row=4, column=1, columnspan=2, **pad)

    tk.Label(seg_frame, text="Epochs").grid(row=5, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_epochs_var).grid(row=5, column=1, columnspan=2, **pad)

    tk.Label(seg_frame, text="Batch").grid(row=6, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_batch_var).grid(row=6, column=1, columnspan=2, **pad)

    tk.Label(seg_frame, text="Img size").grid(row=7, column=0, **pad)
    tk.Entry(seg_frame, textvariable=seg_img_var).grid(row=7, column=1, columnspan=2, **pad)

    tk.Button(seg_frame, text="Start Segmentation Training", command=start_seg_train, bg="#1976d2", fg="white").grid(row=8, column=0, columnspan=3, padx=10, pady=10, sticky="ew")
    tk.Label(seg_frame, textvariable=seg_status_var, fg="blue").grid(row=9, column=0, columnspan=3, **pad)

    root.mainloop()


def main():
    # Default: launch UI. Use --cli to run without GUI.
    if len(sys.argv) == 1 or (len(sys.argv) > 1 and sys.argv[1] != "--cli"):
        launch_ui()
        return

    DATA_YAML = Path(__file__).parent / "dataset_yolo" / "data.yaml"
    MODEL_SIZE = 'n'
    EPOCHS = 100
    BATCH_SIZE = 16
    IMG_SIZE = 640

    print(f"\n[QUESTION] Start detection training with these settings?")
    print(f"  data.yaml: {DATA_YAML}")
    print(f"  Model Size: YOLOv8{MODEL_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Image Size: {IMG_SIZE}x{IMG_SIZE}")
    user_input = input("Press ENTER to continue, or 'q' to quit: ").strip().lower()
    if user_input == 'q':
        print("[QUIT] Training cancelled by user")
        return

    run_detection_pipeline(
        data_yaml_path=DATA_YAML,
        model_size=MODEL_SIZE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE
    )


if __name__ == "__main__":
    main()
