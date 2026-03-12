import os
import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
import cv2
from ultralytics import YOLO


def resolve_default_model() -> Path:
    roaming = Path.home() / "AppData" / "Roaming" / "StabilityMatrix" / "Packages" / "Stable Diffusion WebUI Forge" / "runs" / "segment" / "runs" / "segment" / "football_segmentation" / "weights" / "best.pt"
    local = Path(__file__).resolve().parent.parent / "best_segmentation.pt"
    return roaming if roaming.exists() else local


def save_yolo_seg(result, label_path: Path, img_w: int, img_h: int) -> None:
    lines = []
    if not getattr(result, "masks", None) or result.masks is None:
        label_path.write_text("")
        return
    boxes = result.boxes.xywh.cpu().numpy() if result.boxes is not None else []
    classes = result.boxes.cls.cpu().numpy().astype(int) if result.boxes is not None else []
    masks = result.masks.xy if result.masks is not None else []
    for cls_id, box, poly in zip(classes, boxes, masks):
        x_c, y_c, w, h = box
        norm_xc = x_c / img_w
        norm_yc = y_c / img_h
        norm_w = w / img_w
        norm_h = h / img_h
        flat_poly = []
        for x, y in poly:
            flat_poly.extend([x / img_w, y / img_h])
        line = " ".join([str(cls_id), f"{norm_xc:.6f}", f"{norm_yc:.6f}", f"{norm_w:.6f}", f"{norm_h:.6f}"] + [f"{p:.6f}" for p in flat_poly])
        lines.append(line)
    label_path.write_text("\n".join(lines))


def auto_label_frames(video_path: Path, model_path: Path, output_dir: Path, frame_stride: int, max_frames: int, conf: float, imgsz: int, status_cb) -> None:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    output_images = output_dir / "images"
    output_labels = output_dir / "labels"
    output_images.mkdir(parents=True, exist_ok=True)
    output_labels.mkdir(parents=True, exist_ok=True)

    status_cb("Loading model...")
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0
    saved = 0

    status_cb("Processing frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue

        img_h, img_w = frame.shape[:2]
        res = model.predict(source=frame, conf=conf, imgsz=imgsz, verbose=False)[0]

        img_name = f"frame_{frame_idx:06d}.jpg"
        lbl_name = f"frame_{frame_idx:06d}.txt"
        img_path = output_images / img_name
        lbl_path = output_labels / lbl_name

        cv2.imwrite(str(img_path), frame)
        save_yolo_seg(res, lbl_path, img_w=img_w, img_h=img_h)

        saved += 1
        frame_idx += 1
        status_cb(f"Saved {saved} / {max_frames} (frame {frame_idx}/{total or 'N/A'})")
        if saved >= max_frames:
            break

    cap.release()
    status_cb(f"Done. Saved {saved} frames to {output_dir}")


def launch_gui():
    root = tk.Tk()
    root.title("Active Labeling Helper")
    root.geometry("520x320")

    default_model = resolve_default_model()

    video_var = tk.StringVar()
    model_var = tk.StringVar(value=str(default_model))
    out_var = tk.StringVar(value=str(Path("auto_labels")))
    stride_var = tk.StringVar(value="5")
    max_var = tk.StringVar(value="200")
    conf_var = tk.StringVar(value="0.2")
    imgsz_var = tk.StringVar(value="896")
    status_var = tk.StringVar(value="Idle")

    def pick_video():
        path = filedialog.askopenfilename(title="Select video", filetypes=[("Video files", "*.mp4;*.avi;*.mov;*.mkv"), ("All files", "*.*")])
        if path:
            video_var.set(path)

    def pick_model():
        path = filedialog.askopenfilename(title="Select model (.pt)", filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")])
        if path:
            model_var.set(path)

    def pick_out():
        path = filedialog.askdirectory(title="Select output folder")
        if path:
            out_var.set(path)

    def set_status(msg: str):
        status_var.set(msg)
        root.update_idletasks()

    def run():
        try:
            video_path = Path(video_var.get())
            model_path = Path(model_var.get())
            out_dir = Path(out_var.get())
            stride = int(stride_var.get())
            max_frames = int(max_var.get())
            conf = float(conf_var.get())
            imgsz = int(imgsz_var.get())
        except Exception as e:
            messagebox.showerror("Invalid input", str(e))
            return

        if stride <= 0 or max_frames <= 0:
            messagebox.showerror("Invalid input", "Stride and max frames must be positive")
            return

        try:
            set_status("Running...")
            auto_label_frames(video_path, model_path, out_dir, stride, max_frames, conf, imgsz, set_status)
            messagebox.showinfo("Done", f"Saved frames and labels to {out_var.get()}")
        except Exception as e:
            messagebox.showerror("Error", str(e))
        finally:
            set_status("Idle")

    pad = {"padx": 6, "pady": 4, "sticky": "w"}

    tk.Label(root, text="Video").grid(row=0, column=0, **pad)
    tk.Entry(root, textvariable=video_var, width=50).grid(row=0, column=1, **pad)
    tk.Button(root, text="...", command=pick_video, width=4).grid(row=0, column=2, **pad)

    tk.Label(root, text="Model (.pt)").grid(row=1, column=0, **pad)
    tk.Entry(root, textvariable=model_var, width=50).grid(row=1, column=1, **pad)
    tk.Button(root, text="...", command=pick_model, width=4).grid(row=1, column=2, **pad)

    tk.Label(root, text="Output folder").grid(row=2, column=0, **pad)
    tk.Entry(root, textvariable=out_var, width=50).grid(row=2, column=1, **pad)
    tk.Button(root, text="...", command=pick_out, width=4).grid(row=2, column=2, **pad)

    tk.Label(root, text="Frame stride").grid(row=3, column=0, **pad)
    tk.Entry(root, textvariable=stride_var, width=8).grid(row=3, column=1, **pad)

    tk.Label(root, text="Max frames").grid(row=4, column=0, **pad)
    tk.Entry(root, textvariable=max_var, width=8).grid(row=4, column=1, **pad)

    tk.Label(root, text="Conf thresh").grid(row=5, column=0, **pad)
    tk.Entry(root, textvariable=conf_var, width=8).grid(row=5, column=1, **pad)

    tk.Label(root, text="Img size").grid(row=6, column=0, **pad)
    tk.Entry(root, textvariable=imgsz_var, width=8).grid(row=6, column=1, **pad)

    tk.Button(root, text="Run auto-label", command=run, width=18).grid(row=7, column=1, **pad)
    tk.Label(root, textvariable=status_var).grid(row=8, column=0, columnspan=3, **pad)

    root.mainloop()


if __name__ == "__main__":
    launch_gui()
