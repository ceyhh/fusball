"""
Football Analysis Tool - Play-only YOLO-World flow
Simplified Tk UI that auto-prepares the YOLO-World detector and plays detections.
"""

import os
import sys
from pathlib import Path
from datetime import timedelta

import cv2
import numpy as np

try:
    from ultralytics import YOLO, YOLOWorld
    import supervision as sv
except ImportError as exc:  # pragma: no cover - handled at runtime
    print("[ERROR] Missing ultralytics or supervision. Run `pip install ultralytics supervision opencv-python`.\n")
    raise

try:
    from roboflow import Roboflow
    ROBOFLOW_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    ROBOFLOW_AVAILABLE = False


def ensure_world_model(weights_dir: Path | None = None) -> Path:
    """Ensure football_detector.pt exists; create with YOLO-World if missing."""
    if weights_dir is None:
        weights_dir = Path(__file__).parent
    model_path = weights_dir / "football_detector.pt"
    if model_path.exists():
        return model_path
    try:
        print("[MODEL] football_detector.pt missing; creating with YOLO-World...")
        base = YOLOWorld("yolov8s-worldv2.pt")
        base.set_classes(["ball", "player", "soccer goal"])
        base.save(str(model_path))
        print(f"[MODEL] Saved: {model_path}")
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[ERROR] Failed to prepare YOLO-World model: {exc}")
    return model_path


class FootballAnalyzer:
    """Core analyzer: loads YOLO(-World), processes video, and surfaces critical moments."""

    def __init__(self):
        # Data and model
        self.video_path: str | None = None
        self.model = None
        self.device = "cpu"
        self.roboflow_api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
        self.roboflow_model_id = "aa-dsdej-ilreg/5"
        self.roboflow_project = None
        self.roboflow_version = None
        self.use_roboflow = False

        # Tracking and state
        self.tracker = None
        self.frame_count = 0
        self.fps = 30
        self.last_detections = None
        self.tracker_label_streak = {}  # Clear old incorrect labels
        self.ball_tracker_id = None
        self.player_trails: dict[int, list[tuple[int, int]]] = {}
        self.player_bboxes: dict[int, tuple[float, float]] = {}
        self.ball_trail: list[tuple[int, int]] = []
        self.prev_player_centers: list[tuple[int, int]] = []
        self.curr_player_centers: list[tuple[int, int]] = []
        self.prev_player_sizes: list[float] = []
        self.curr_player_sizes: list[float] = []
        self.white_ball_center: tuple[int, int] | None = None
        self.field_lines = None
        self.last_frame_shape = None

        # Goal and critical detection
        self.goal_points_a = []
        self.goal_points_b = []
        self.goal_mask_a = None
        self.goal_mask_b = None
        self.goal_cooldown = 5.0
        self.team_a_score = 0
        self.team_b_score = 0
        self.goals_log: list[str] = []
        self.last_goal_time = 0.0
        self.enable_goal_events = False

        self.critical_log: list[str] = []
        self.last_critical_time = -30.0
        self.last_critical_goal = None
        self.critical_display_until = 0.0
        self.critical_cooldown = 10.0
        self.critical_display_seconds = 3.0
        self.run_speed_threshold = 3.5
        self.speed_window = 5
        self.critical_min_runners = 3
        # Runner speed thresholds (1-second basis, will be multiplied by detection window factor)
        self.speed_ratio_fast = 3.0  # 3 oyuncu ile minimum hız oranı
        self.speed_ratio_mid = 2.2   # 4 oyuncu ile minimum hız oranı
        self.detection_window_seconds = 2.0  # çalışan oyuncu zaman penceresi
        self.detection_window_factor = 1.0  # eşik çarpanını yumuşat
        self.half_density_threshold = 0.75  # yarıca yoğunluk trigger eşiği (%75)
        self.density_release_threshold = 0.50  # yarıca yoğunluk bırakma eşiği (%50)
        self.pressure_release_seconds = 2.0
        self.pressure_switch_cooldown = 2.0
        self.critical_save_dir = Path("critical_moments")
        self.tracker_label_streak: dict[int, tuple[str, int]] = {}
        self.last_critical_side = None
        self.last_critical_reason = None
        self.critical_active_side = None
        self.critical_active_reason_key = None
        self.pressure_active_until = 0.0
        self.last_pressure_switch_time = 0.0
        self.density_active_a = False
        self.density_active_b = False
        self.pressure_active_a = False
        self.pressure_active_b = False

        # Config
        self.on_critical = None
        self.use_preview = False
        self.inference_skip_frames = 1
        self.max_trail_length = 40

    # ---------- Utility helpers ----------
    def detect_device(self) -> str:
        """Pick CUDA when available, otherwise CPU."""
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def enhance_frame(self, frame):
        """Light enhancement to help detection."""
        try:
            return cv2.convertScaleAbs(frame, alpha=1.1, beta=5)
        except Exception:
            return frame

    # ---------- Model loading ----------
    def load_model(self, model_path: str | None = None, use_roboflow_inference: bool = False) -> bool:
        """Load YOLO/YOLO-World weights. Prefers football_detector.pt."""
        api_key = self.roboflow_api_key

        if use_roboflow_inference and not api_key:
            print("[INFO] ROBOFLOW_API_KEY not found")
            api_key = input("Enter Roboflow API key (or press ENTER to skip): ").strip()
            self.roboflow_api_key = api_key

        if use_roboflow_inference and api_key and ROBOFLOW_AVAILABLE:
            try:
                print("[ROBOFLOW] Connecting to Roboflow...")
                print(f"[ROBOFLOW] Model: {self.roboflow_model_id}")
                rf = Roboflow(api_key=api_key)
                self.roboflow_project = rf.workspace().project("aa-dsdej-ilreg")
                self.roboflow_version = self.roboflow_project.version("5")
                self.model = self.roboflow_version.model
                self.use_roboflow = True
                print("[SUCCESS] Roboflow model connected! Using hosted inference.")
                return True
            except Exception as exc:
                print(f"[WARN] Roboflow connection failed: {exc}")
                print("[INFO] Falling back to local model loading...")

        def try_load(path: Path, device: str):
            path_str = str(path)
            try:
                mdl = YOLO(path_str)
                mdl.to(device)
                print("[MODEL] Loaded successfully as YOLO model")
                return mdl
            except Exception as exc:
                print(f"[WARN] Standard YOLO load failed: {exc}")
            try:
                import torch

                checkpoint = torch.load(path_str, map_location=device)
                if isinstance(checkpoint, dict):
                    for key in ["model", "net", "state_dict", "model_state_dict", "ema", "best_fitness"]:
                        if key in checkpoint:
                            try:
                                mdl = YOLO("yolov8n-seg.pt")
                                if isinstance(checkpoint[key], dict):
                                    mdl.model.load_state_dict(checkpoint[key])
                                else:
                                    mdl.model = checkpoint[key]
                                mdl.to(device)
                                print(f"[MODEL] Loaded from checkpoint key '{key}'")
                                return mdl
                            except Exception:
                                continue
            except Exception as exc:
                print(f"[WARN] Custom checkpoint load failed: {exc}")
            return None

        try:
            self.device = self.detect_device()
            print(f"[DEVICE] Using: {self.device.upper()}")

            default_weights = ensure_world_model()
            resolved_path = None
            if model_path:
                model_path_obj = Path(model_path)
                if not model_path_obj.is_absolute():
                    model_path_obj = Path(__file__).parent / model_path_obj
                resolved_path = model_path_obj

            if resolved_path and resolved_path.exists():
                print(f"[MODEL] Loading: {resolved_path}")
                self.model = try_load(resolved_path, self.device)
                if self.model is None and default_weights.exists() and default_weights != resolved_path:
                    print(f"[MODEL] Trying local weights: {default_weights}")
                    self.model = try_load(default_weights, self.device)
            elif default_weights.exists():
                print(f"[MODEL] Loading: {default_weights}")
                self.model = try_load(default_weights, self.device)

            if self.model is None:
                print("[MODEL] Using YOLOv8 Segmentation Large as fallback...")
                self.model = try_load(Path("yolov8l-seg.pt"), self.device)
            if self.model is None:
                print("[MODEL] Fallback to YOLOv8m-seg...")
                self.model = try_load(Path("yolov8m-seg.pt"), self.device)
            if self.model is None:
                print("[MODEL] Fallback to YOLOv8n-seg...")
                self.model = try_load(Path("yolov8n-seg.pt"), self.device)

            if self.model is None:
                raise RuntimeError("All model loading strategies failed")

            try:
                model_task = getattr(self.model, "task", "unknown")
                model_names = getattr(self.model, "names", {})
                print(f"[INFO] Model task: {model_task}; classes: {len(model_names)}")
                if model_names:
                    print(f"[INFO] Class names: {model_names}")
            except Exception:
                pass

            print(f"[SUCCESS] Model loaded on {self.device.upper()}!")
            return True
        except Exception as exc:
            print(f"[ERROR] Model load failed: {exc}")
            return False

    # ---------- Detection helpers ----------
    def detect_white_ball(self, frame, roi=None):
        """Detect white ball with optional ROI for faster search."""
        try:
            search_frame = frame
            offset_x, offset_y = 0, 0
            
            if roi is not None:
                x1, y1, x2, y2 = roi
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                if x2 > x1 and y2 > y1:
                    search_frame = frame[y1:y2, x1:x2]
                    offset_x, offset_y = x1, y1
            
            hsv = cv2.cvtColor(search_frame, cv2.COLOR_BGR2HSV)
            lower_white = np.array([0, 0, 180])
            upper_white = np.array([180, 50, 255])
            mask = cv2.inRange(hsv, lower_white, upper_white)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                valid_contours = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * (area / (perimeter * perimeter))
                        if 20 < area < 7000 and circularity > 0.25:
                            valid_contours.append(cnt)
                if valid_contours:
                    largest = max(valid_contours, key=cv2.contourArea)
                    (x, y), _ = cv2.minEnclosingCircle(largest)
                    self.white_ball_center = (int(x) + offset_x, int(y) + offset_y)
                    return True
            return False
        except Exception:
            return False

    def detect_field_lines(self, frame):
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.bilateralFilter(gray, 9, 75, 75)
            edges = cv2.Canny(gray, 80, 200)
            kernel = cv2.getStructuringElement(cv2.MORPH_LINE, (5, 5))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=150, maxLineGap=15)
            if lines is not None:
                valid_lines = []
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                    if length > 150:
                        valid_lines.append(line)
                if valid_lines:
                    self.field_lines = valid_lines
                    return True
            return False
        except Exception:
            return False

    def select_video_direct(self, video_path):
        if Path(video_path).exists():
            self.video_path = video_path
            print(f"SUCCESS: Video loaded: {Path(video_path).name}")
            return True
        print(f"ERROR: Video file not found: {video_path}")
        return False

    def auto_detect_goal(self, frame):
        print("\nDetecting goal areas automatically...")
        try:
            enhanced_frame = self.enhance_frame(frame)
            if self.use_roboflow:
                import tempfile

                with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                    cv2.imwrite(tmp.name, enhanced_frame)
                    tmp_path = tmp.name
                results = self.model.predict(tmp_path, confidence=25).json()
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
                class_names = {}
                if "predictions" in results:
                    for i, pred in enumerate(results["predictions"]):
                        class_names[i] = pred["class"]
            else:
                results = self.model(enhanced_frame, verbose=False, conf=0.03, device=self.device)[0]
                class_names = results.names

            goal_keywords = ["goal", "goalpost", "net", "pole", "post", "kale", "gate", "gol"]
            goal_boxes = []

            if self.use_roboflow:
                if "predictions" in results:
                    for pred in results["predictions"]:
                        class_name = pred.get("class", "").lower()
                        if any(keyword in class_name for keyword in goal_keywords):
                            x_center = pred["x"]
                            y_center = pred["y"]
                            width = pred["width"]
                            height = pred["height"]
                            x1 = int(x_center - width / 2)
                            y1 = int(y_center - height / 2)
                            x2 = int(x_center + width / 2)
                            y2 = int(y_center + height / 2)
                            conf = pred["confidence"]
                            goal_boxes.append((x1, y1, x2, y2, conf))
            else:
                for class_id, class_name in class_names.items():
                    if any(keyword in class_name.lower() for keyword in goal_keywords):
                        boxes = results.boxes
                        for box in boxes:
                            if int(box.cls[0]) == class_id:
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                conf = float(box.conf[0])
                                goal_boxes.append((x1, y1, x2, y2, conf))

            if len(goal_boxes) >= 2:
                goal_boxes.sort(key=lambda box: (box[0] + box[2]) / 2)
                x1, y1, x2, y2, conf1 = goal_boxes[0]
                self.goal_points_a = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                x1, y1, x2, y2, conf2 = goal_boxes[1]
                self.goal_points_b = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                print(f"SUCCESS: Both goal areas detected by AI ({conf1:.2f}, {conf2:.2f})")
                return True
            if len(goal_boxes) == 1:
                x1, y1, x2, y2, _ = goal_boxes[0]
                frame_center = frame.shape[1] / 2
                box_center = (x1 + x2) / 2
                if box_center < frame_center:
                    self.goal_points_a = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                    print("INFO: Only left goal area detected. Manual selection for Goal B needed...")
                else:
                    self.goal_points_b = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                    print("INFO: Only right goal area detected. Manual selection for Goal A needed...")
                return False
            print("INFO: Auto detection failed. Manual selection needed...")
            return False
        except Exception as exc:
            print(f"WARNING: Goal detection error: {exc}")
            return False

    def process_video(self):
        if not self.video_path or not self.model:
            print("ERROR: Video or model not loaded!")
            return

        if self.use_roboflow:
            print("[INFO] Using Roboflow hosted inference")

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print("ERROR: Cannot open video!")
            return

        self.team_a_score = 0
        self.team_b_score = 0
        self.goals_log = []
        self.critical_log = []
        self.last_goal_time = -999.0
        self.last_critical_time = -30
        self.last_critical_goal = None
        self.critical_display_until = 0
        self.last_critical_side = None
        self.last_critical_reason = None
        self.critical_active_side = None
        self.critical_active_reason_key = None
        self.pressure_active_until = 0.0
        self.last_pressure_switch_time = 0.0
        self.density_active_a = False
        self.density_active_b = False
        self.pressure_active_a = False
        self.pressure_active_b = False

        self.fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30

        self.fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / self.fps if self.fps else 0

        print(f"FPS: {self.fps}")
        print(f"Total Frames: {total_frames}")
        print(f"Duration: {str(timedelta(seconds=int(duration)))}")

        ret, first_frame = cap.read()
        if not ret:
            print("ERROR: Cannot read first frame!")
            return

        h, w = first_frame.shape[:2]
        if not self.auto_detect_goal(first_frame):
            margin = int(w * 0.05)
            goal_width = int(w * 0.15)
            goal_height = int(h * 0.4)
            goal_y = int(h * 0.3)
            self.goal_points_a = [(margin, goal_y), (margin + goal_width, goal_y), (margin + goal_width, goal_y + goal_height), (margin, goal_y + goal_height)]
            self.goal_points_b = [(w - margin - goal_width, goal_y), (w - margin, goal_y), (w - margin, goal_y + goal_height), (w - margin - goal_width, goal_y + goal_height)]
            print(f"[DEFAULT] Goal A: left side {self.goal_points_a}")
            print(f"[DEFAULT] Goal B: right side {self.goal_points_b}")

        # Use ByteTrack; if missing, continue without tracking
        if hasattr(sv, "ByteTrack"):
            self.tracker = sv.ByteTrack()
        else:
            self.tracker = None
            print("[WARN] supervision.ByteTrack not found; continuing without tracking")
        self.frame_count = 0
        self.ball_trail = []

        print("\n[START] Analysis started... (Press Q to stop)")
        print("=" * 60)

        window_name = "FOOTBALL ANALYSIS - Press Q to quit"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("\n[END] Video finished!")
                break
            self.frame_count += 1
            processed_frame = self.process_frame(frame)
            processed_frame = self.draw_scoreboard(processed_frame)
            cv2.imshow(window_name, processed_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                print("\n[STOP] Stopped by user")
                break

        cap.release()
        cv2.destroyAllWindows()
        self.print_summary()

    def convert_roboflow_to_detections(self, roboflow_results, frame_shape):
        h, w = frame_shape[:2]
        if "predictions" not in roboflow_results or len(roboflow_results["predictions"]) == 0:
            return sv.Detections.empty()
        predictions = roboflow_results["predictions"]
        xyxy = []
        class_ids = []
        confidences = []
        class_names = []
        masks_list = []
        for pred in predictions:
            x_center = pred.get("x", 0)
            y_center = pred.get("y", 0)
            width = pred.get("width", 0)
            height = pred.get("height", 0)
            if x_center == 0 and y_center == 0:
                continue
            x1 = x_center - width / 2
            y1 = y_center - height / 2
            x2 = x_center + width / 2
            y2 = y_center + height / 2
            xyxy.append([x1, y1, x2, y2])
            confidences.append(pred.get("confidence", 0.5))
            class_names.append(pred.get("class", "unknown"))
            class_ids.append(0)
            if "points" in pred and len(pred["points"]) > 0:
                mask = np.zeros((h, w), dtype=np.uint8)
                pts = np.array([[int(p["x"]), int(p["y"])] for p in pred["points"]], dtype=np.int32)
                pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
                pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
                cv2.fillPoly(mask, [pts], 255)
                masks_list.append(mask)
            elif "mask" in pred:
                masks_list.append(pred["mask"])
            else:
                masks_list.append(None)
        if len(xyxy) == 0:
            return sv.Detections.empty()
        detections = sv.Detections(xyxy=np.array(xyxy), confidence=np.array(confidences), class_id=np.array(class_ids))
        detections.data = {"class_name": class_names}
        valid_masks = [m for m in masks_list if m is not None]
        if len(valid_masks) > 0 and len(valid_masks) == len(xyxy):
            detections.mask = np.array(valid_masks)
        return detections

    def process_frame(self, frame):
        try:
            self.last_frame_shape = frame.shape
            skip_inference = (self.frame_count % self.inference_skip_frames) != 0
            white_ball_detected = False
            if skip_inference and self.last_detections is not None:
                detections = self.last_detections
            else:
                frame = self.enhance_frame(frame)
                if self.frame_count % 30 == 0:
                    self.detect_field_lines(frame)
                
                search_roi = None
                if len(self.ball_trail) >= 3:
                    last_positions = self.ball_trail[-3:]
                    xs = [p[0] for p in last_positions]
                    ys = [p[1] for p in last_positions]
                    vx = xs[-1] - xs[0]
                    vy = ys[-1] - ys[0]
                    predicted_x = xs[-1] + int(vx * 1.5)
                    predicted_y = ys[-1] + int(vy * 1.5)
                    search_radius = 100
                    search_roi = (
                        predicted_x - search_radius,
                        predicted_y - search_radius,
                        predicted_x + search_radius,
                        predicted_y + search_radius
                    )
                elif len(self.ball_trail) >= 1:
                    last_x, last_y = self.ball_trail[-1]
                    search_radius = 120
                    search_roi = (
                        last_x - search_radius,
                        last_y - search_radius,
                        last_x + search_radius,
                        last_y + search_radius
                    )
                
                white_ball_detected = self.detect_white_ball(frame, roi=search_roi)
                if self.use_roboflow:
                    import tempfile

                    success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if success:
                        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                            tmp.write(buffer.tobytes())
                            tmp_path = tmp.name
                        results = self.model.predict(tmp_path, confidence=40).json()
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass
                        detections = self.convert_roboflow_to_detections(results, frame.shape)
                    else:
                        detections = sv.Detections.empty()
                else:
                    results = self.model(frame, verbose=False, conf=0.30, device=self.device)[0]
                    detections = sv.Detections.from_ultralytics(results)
                    if results.masks is not None:
                        detections.mask = results.masks.data.cpu().numpy()

                    # Per-class confidence filtering
                    if len(detections) > 0:
                        cls_names = results.names if hasattr(results, "names") else self.model.names
                        keep_idxs = []
                        for i, (cid, score) in enumerate(zip(detections.class_id, detections.confidence)):
                            name = cls_names[int(cid)].lower() if cls_names else ""
                            thr = 0.30
                            if "ball" in name:
                                thr = 0.02
                            elif "goal" in name:
                                thr = 0.30
                            elif "player" in name or "person" in name:
                                thr = 0.30
                            if float(score) >= thr:
                                keep_idxs.append(i)
                        if keep_idxs and len(keep_idxs) < len(detections):
                            detections = detections[keep_idxs]
                        elif not keep_idxs:
                            detections = sv.Detections.empty()
                self.last_detections = detections

            mask_cache = getattr(detections, "mask", None)
            if self.tracker and len(detections) > 0:
                detections = self.tracker.update_with_detections(detections)
                if mask_cache is not None and getattr(detections, "mask", None) is None:
                    detections.mask = mask_cache

            box_annotator = sv.BoxAnnotator(thickness=2, color=sv.Color.from_hex("#00FF00"))
            label_annotator = sv.LabelAnnotator(text_thickness=2, text_scale=0.8, text_color=sv.Color.from_hex("#FFFFFF"), text_padding=10)

            labels = []
            ball_detected = False
            ball_bbox = None
            goals_detected = []
            player_centers = []
            player_sizes = []

            for i, (bbox, class_id, tracker_id) in enumerate(zip(
                detections.xyxy,
                detections.class_id,
                detections.tracker_id if detections.tracker_id is not None else [None] * len(detections)
            )):
                if self.use_roboflow:
                    class_name = detections.data.get("class_name", [])[i] if detections.data and "class_name" in detections.data else f"class_{class_id}"
                else:
                    class_name = self.model.names[class_id]

                # Stabilize tracker label AFTER confidence filtering
                if tracker_id is not None:
                    prev_label, prev_count = self.tracker_label_streak.get(tracker_id, (class_name, 0))
                    if prev_label == class_name:
                        prev_count += 1
                    else:
                        prev_label, prev_count = class_name, 1
                    self.tracker_label_streak[tracker_id] = (prev_label, prev_count)
                    # Only stabilize if we have enough consistent detections with proper confidence
                    if prev_count >= 45:
                        class_name = prev_label

                # Clean old tracker entries to prevent memory buildup
                current_ids = set(detections.tracker_id) if detections.tracker_id is not None else set()
                old_ids = set(self.tracker_label_streak.keys()) - current_ids
                for old_id in old_ids:
                    if len(self.tracker_label_streak) > 100:  # Keep only recent 100 trackers
                        self.tracker_label_streak.pop(old_id, None)
                if "goal" in class_name.lower():
                    if hasattr(detections, "mask") and detections.mask is not None and i < len(detections.mask):
                        mask = detections.mask[i]
                        x_center = (bbox[0] + bbox[2]) / 2
                        goals_detected.append({"x": x_center, "mask": mask, "bbox": bbox})
                    labels.append("ALAN")
                if "ball" in class_name.lower() or "sports ball" in class_name.lower():
                    ball_detected = True
                    ball_bbox = bbox
                    self.ball_tracker_id = tracker_id
                    x1, y1, x2, y2 = bbox
                    ball_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    if white_ball_detected and self.white_ball_center:
                        ball_center = (int(0.4 * ball_center[0] + 0.6 * self.white_ball_center[0]), int(0.4 * ball_center[1] + 0.6 * self.white_ball_center[1]))
                    self.ball_trail.append(ball_center)
                    if len(self.ball_trail) > self.max_trail_length:
                        self.ball_trail.pop(0)
                    if self.enable_goal_events:
                        self.check_goal(bbox)
                    track_label = f"BALL #{tracker_id}" if tracker_id is not None else "BALL"
                    labels.append(track_label)
                elif "player" in class_name.lower() or "person" in class_name.lower():
                    x1, y1, x2, y2 = bbox
                    height = y2 - y1
                    width = x2 - x1
                    area = height * width
                    if height > 6 and width > 3 and area > 30:
                        player_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                        player_size = float(np.sqrt(max(area, 1.0)))
                        player_centers.append(player_center)
                        player_sizes.append(player_size)
                        if tracker_id is not None:
                            if tracker_id not in self.player_trails:
                                self.player_trails[tracker_id] = []
                            self.player_trails[tracker_id].append(player_center)
                            max_trail_len = int(self.fps * 1.5)
                            if len(self.player_trails[tracker_id]) > max_trail_len:
                                self.player_trails[tracker_id].pop(0)
                            self.player_bboxes[tracker_id] = (width, height)
                            track_label = f"P#{tracker_id}" if tracker_id is not None else "PLAYER"
                            labels.append(track_label)
                else:
                    labels.append(class_name)

            if len(goals_detected) >= 2:
                goals_detected.sort(key=lambda g: g["x"])
                self.goal_mask_a = goals_detected[0]["mask"]
                self.goal_mask_b = goals_detected[1]["mask"]
            elif len(goals_detected) == 1:
                x_center = goals_detected[0]["x"]
                frame_center = frame.shape[1] / 2
                if x_center < frame_center:
                    self.goal_mask_a = goals_detected[0]["mask"]
                else:
                    self.goal_mask_b = goals_detected[0]["mask"]

            annotated_frame = frame.copy()
            mask_data = getattr(detections, "mask", None)
            if mask_data is not None and len(mask_data) > 0 and len(detections) > 0:
                try:
                    mask_overlay = annotated_frame.copy()
                    mask_count = 0
                    goal_count = 0
                    player_count = 0
                    if len(mask_data) != len(detections):
                        min_len = min(len(mask_data), len(detections))
                        mask_data = mask_data[:min_len]
                        detections.class_id = detections.class_id[:min_len]
                        if detections.tracker_id is not None:
                            detections.tracker_id = detections.tracker_id[:min_len]
                    for idx, mask in enumerate(mask_data):
                        if mask is not None and getattr(mask, "size", 0) > 0:
                            # Use the processed label instead of raw class name for color consistency
                            if idx < len(labels):
                                label_text = labels[idx].upper()
                                if "ALAN" in label_text:
                                    color = (0, 255, 255) if goal_count == 0 else (255, 0, 255)
                                    goal_count += 1
                                elif "BALL" in label_text:
                                    color = (0, 165, 255)
                                elif "PLAYER" in label_text or "P#" in label_text:
                                    color = (50, 255, 50)
                                    player_count += 1
                                elif "HALISAHA" in label_text or "FIELD" in label_text:
                                    color = (100, 100, 100)
                                else:
                                    colors = [(255, 50, 50), (50, 100, 255), (255, 255, 0), (128, 0, 255), (0, 255, 128)]
                                    color = colors[idx % len(colors)]
                            else:
                                # Fallback to original method if label not available
                                class_id = int(detections.class_id[idx])
                                class_name = self.model.names[class_id].lower() if hasattr(self.model, "names") else ""
                                if "goal" in class_name:
                                    color = (0, 255, 255) if goal_count == 0 else (255, 0, 255)
                                    goal_count += 1
                                elif "ball" in class_name:
                                    color = (0, 165, 255)
                                elif "player" in class_name or "person" in class_name:
                                    color = (50, 255, 50)
                                    player_count += 1
                                elif "halisaha" in class_name or "field" in class_name:
                                    color = (100, 100, 100)
                                else:
                                    colors = [(255, 50, 50), (50, 100, 255), (255, 255, 0), (128, 0, 255), (0, 255, 128)]
                                    color = colors[idx % len(colors)]
                            if len(mask.shape) == 3:
                                mask = mask[0]
                            target_h, target_w = annotated_frame.shape[0], annotated_frame.shape[1]
                            if mask.shape != (target_h, target_w):
                                mask = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_NEAREST)
                            if mask.dtype != np.uint8:
                                mask_min, mask_max = mask.min(), mask.max()
                                if mask_max > mask_min:
                                    mask = ((mask - mask_min) / (mask_max - mask_min) * 255).astype(np.uint8)
                                else:
                                    mask = (mask * 255).astype(np.uint8)
                            mask_bool = mask > 10
                            if np.any(mask_bool):
                                for c in range(3):
                                    mask_overlay[:, :, c] = np.where(mask_bool, color[c], mask_overlay[:, :, c])
                                mask_count += 1
                    annotated_frame = cv2.addWeighted(annotated_frame, 0.3, mask_overlay, 0.7, 0)
                    critical_count = len(self.critical_log)
                    stats_text = f"Players:{player_count} Masks:{mask_count} Kritik:{critical_count}"
                    text_size = cv2.getTextSize(stats_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    text_x = annotated_frame.shape[1] - text_size[0] - 10
                    cv2.putText(annotated_frame, stats_text, (text_x, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                except Exception as exc:
                    print(f"[WARN] Mask rendering error: {exc}")

            # Ensure label count matches detections
            if len(labels) != len(detections):
                if len(labels) > len(detections):
                    labels = labels[: len(detections)]
                else:
                    labels.extend(["obj"] * (len(detections) - len(labels)))

            try:
                annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
                annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            except Exception as exc:
                # Fallback: draw boxes manually so detections stay visible
                print(f"[WARN] Annotator fallback: {exc}")
                for i, bbox in enumerate(detections.xyxy):
                    x1, y1, x2, y2 = map(int, bbox)
                    label = labels[i] if i < len(labels) else "obj"
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if self.field_lines is not None and len(self.field_lines) > 0:
                for line in self.field_lines[:5]:
                    x1, y1, x2, y2 = line[0]
                    length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
                    if length > 200:
                        cv2.line(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)

            # Trails disabled per request; data is still kept internally
            self.curr_player_centers = player_centers
            self.curr_player_sizes = player_sizes

            critical_goal = self.evaluate_critical_moment()
            current_time = self.frame_count / self.fps
            if critical_goal:
                self.last_critical_goal = critical_goal
                self.critical_display_until = current_time + self.critical_display_seconds
                try:
                    self.save_critical_frame(annotated_frame, current_time, critical_goal)
                except Exception as exc:
                    print(f"[WARN] Could not save critical frame: {exc}")
            if current_time <= self.critical_display_until and self.last_critical_goal:
                cv2.putText(annotated_frame, f"KRITIK AN - {self.last_critical_goal}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

            self.prev_player_centers = self.curr_player_centers
            self.prev_player_sizes = self.curr_player_sizes

            time_str = str(timedelta(seconds=int(current_time)))
            cv2.putText(annotated_frame, f"Time: {time_str} | Frame: {self.frame_count}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            return annotated_frame
        except Exception as exc:
            print(f"WARNING: Frame processing error: {exc}")
            return frame

    def check_goal(self, ball_bbox):
        current_time = self.frame_count / self.fps
        # İlk 1 saniye goal kontrolü yapma
        if current_time < 1.0:
            return
        if current_time - self.last_goal_time < self.goal_cooldown:
            return
        x1, y1, x2, y2 = ball_bbox
        ball_center_x = int((x1 + x2) / 2)
        ball_center_y = int((y1 + y2) / 2)
        if self.goal_mask_a is not None:
            try:
                if ball_center_y < self.goal_mask_a.shape[0] and ball_center_x < self.goal_mask_a.shape[1]:
                    if self.goal_mask_a[ball_center_y, ball_center_x]:
                        self.last_goal_time = current_time
                        self.team_a_score += 1
                        time_str = str(timedelta(seconds=int(current_time)))
                        goal_msg = f"[GOAL!] TEAM A - [{time_str}]"
                        self.goals_log.append(goal_msg)
                        print(goal_msg)
                        return
            except Exception:
                pass
        if self.goal_mask_b is not None:
            try:
                if ball_center_y < self.goal_mask_b.shape[0] and ball_center_x < self.goal_mask_b.shape[1]:
                    if self.goal_mask_b[ball_center_y, ball_center_x]:
                        self.last_goal_time = current_time
                        self.team_b_score += 1
                        time_str = str(timedelta(seconds=int(current_time)))
                        goal_msg = f"[GOAL!] TEAM B - [{time_str}]"
                        self.goals_log.append(goal_msg)
                        print(goal_msg)
                        return
            except Exception:
                pass

    def evaluate_critical_moment(self):
        current_time = self.frame_count / self.fps
        goal_a = self.get_goal_center_and_radius(self.goal_points_a)
        goal_b = self.get_goal_center_and_radius(self.goal_points_b)
        ball_entry_a = self.ball_entered_goal_fast(self.goal_mask_a, self.goal_points_a)
        ball_entry_b = self.ball_entered_goal_fast(self.goal_mask_b, self.goal_points_b)
        runners_a_fast = 0
        runners_b_fast = 0
        runners_a_mid = 0
        runners_b_mid = 0
        runners_a_fast_release = 0
        runners_b_fast_release = 0
        runners_a_mid_release = 0
        runners_b_mid_release = 0
        speed_ratio_fast_release = self.speed_ratio_fast * 0.85
        speed_ratio_mid_release = self.speed_ratio_mid * 0.85
        def approach_ratio(curr_pt, prev_pt, player_size, goal, window_seconds):
            if not goal or player_size <= 0 or window_seconds <= 0:
                return None
            center, radius = goal
            to_goal = center - curr_pt
            dist = float(np.linalg.norm(to_goal))
            if dist <= 0:
                return None
            velocity = (curr_pt - prev_pt) / window_seconds
            approach_speed = float(np.dot(velocity, to_goal / dist))
            if approach_speed <= 0:
                return None
            return (approach_speed / player_size, dist)

        used_trails = False
        for tracker_id, trail in self.player_trails.items():
            window = min(int(self.fps * 3), len(trail))
            if window < 3:
                continue
            if tracker_id not in self.player_bboxes:
                continue
            width, height = self.player_bboxes[tracker_id]
            player_size = float(np.sqrt(width * height))
            if player_size <= 0:
                continue
            used_trails = True

            curr_pt = np.array(trail[-1], dtype=np.float32)
            start_pt = np.array(trail[-window], dtype=np.float32)
            window_seconds = max(window / self.fps, 1.0 / self.fps)

            ratio_a = approach_ratio(curr_pt, start_pt, player_size, goal_a, window_seconds)
            ratio_b = approach_ratio(curr_pt, start_pt, player_size, goal_b, window_seconds)
            if ratio_a is not None or ratio_b is not None:
                pick_a = False
                if ratio_a is not None and ratio_b is not None:
                    if ratio_a[0] > ratio_b[0]:
                        pick_a = True
                    elif ratio_a[0] < ratio_b[0]:
                        pick_a = False
                    else:
                        pick_a = ratio_a[1] <= ratio_b[1]
                elif ratio_a is not None:
                    pick_a = True

                chosen = ratio_a if pick_a else ratio_b
                if chosen is not None:
                    # Trigger için sayma
                    if chosen[0] >= self.speed_ratio_fast * self.detection_window_factor:
                        if pick_a:
                            runners_a_fast += 1
                            runners_a_mid += 1
                        else:
                            runners_b_fast += 1
                            runners_b_mid += 1
                    elif chosen[0] >= self.speed_ratio_mid * self.detection_window_factor:
                        if pick_a:
                            runners_a_mid += 1
                        else:
                            runners_b_mid += 1
                    
                    # Release için sayma (%75 threshold)
                    if chosen[0] >= speed_ratio_fast_release * self.detection_window_factor:
                        if pick_a:
                            runners_a_fast_release += 1
                            runners_a_mid_release += 1
                        else:
                            runners_b_fast_release += 1
                            runners_b_mid_release += 1
                    elif chosen[0] >= speed_ratio_mid_release * self.detection_window_factor:
                        if pick_a:
                            runners_a_mid_release += 1
                        else:
                            runners_b_mid_release += 1

        if not used_trails:
            if self.prev_player_centers and self.curr_player_centers and self.curr_player_sizes:
                prev_pts = np.array(self.prev_player_centers, dtype=np.float32)
                for curr_index, curr_center in enumerate(self.curr_player_centers):
                    curr_pt = np.array(curr_center, dtype=np.float32)
                    diffs = prev_pts - curr_pt
                    dists = np.linalg.norm(diffs, axis=1)
                    nearest = int(np.argmin(dists))
                    prev_pt = prev_pts[nearest]
                    player_size = self.curr_player_sizes[curr_index] if curr_index < len(self.curr_player_sizes) else 0.0
                    if player_size <= 0:
                        continue
                    window_seconds = 1.0 / max(self.fps, 1)

                    ratio_a = approach_ratio(curr_pt, prev_pt, player_size, goal_a, window_seconds)
                    ratio_b = approach_ratio(curr_pt, prev_pt, player_size, goal_b, window_seconds)
                    if ratio_a is not None or ratio_b is not None:
                        pick_a = False
                        if ratio_a is not None and ratio_b is not None:
                            if ratio_a[0] > ratio_b[0]:
                                pick_a = True
                            elif ratio_a[0] < ratio_b[0]:
                                pick_a = False
                            else:
                                pick_a = ratio_a[1] <= ratio_b[1]
                        elif ratio_a is not None:
                            pick_a = True

                        chosen = ratio_a if pick_a else ratio_b
                        if chosen is not None:
                            # Trigger için sayma
                            if chosen[0] >= self.speed_ratio_fast * self.detection_window_factor:
                                if pick_a:
                                    runners_a_fast += 1
                                    runners_a_mid += 1
                                else:
                                    runners_b_fast += 1
                                    runners_b_mid += 1
                            elif chosen[0] >= self.speed_ratio_mid * self.detection_window_factor:
                                if pick_a:
                                    runners_a_mid += 1
                                else:
                                    runners_b_mid += 1
                            
                            # Release için sayma (%75 threshold)
                            if chosen[0] >= speed_ratio_fast_release * self.detection_window_factor:
                                if pick_a:
                                    runners_a_fast_release += 1
                                    runners_a_mid_release += 1
                                else:
                                    runners_b_fast_release += 1
                                    runners_b_mid_release += 1
                            elif chosen[0] >= speed_ratio_mid_release * self.detection_window_factor:
                                if pick_a:
                                    runners_a_mid_release += 1
                                else:
                                    runners_b_mid_release += 1

        pressure_a = runners_a_fast >= 2 or runners_a_mid >= 3 or (runners_a_fast >= 1 and runners_a_mid >= 2)
        pressure_b = runners_b_fast >= 2 or runners_b_mid >= 3 or (runners_b_fast >= 1 and runners_b_mid >= 2)
        pressure_a_release = not (runners_a_fast_release >= 2 or runners_a_mid_release >= 3 or (runners_a_fast_release >= 1 and runners_a_mid_release >= 2))
        pressure_b_release = not (runners_b_fast_release >= 2 or runners_b_mid_release >= 3 or (runners_b_fast_release >= 1 and runners_b_mid_release >= 2))

        total_players = len(self.curr_player_centers)
        players_near_a = 0
        players_near_b = 0
        if total_players >= 4 and (goal_a or goal_b):
            for center in self.curr_player_centers:
                curr_pt = np.array(center, dtype=np.float32)
                if goal_a:
                    center_a, radius_a = goal_a
                    dist_to_a = float(np.linalg.norm(center_a - curr_pt))
                    if dist_to_a <= radius_a:
                        players_near_a += 1
                if goal_b:
                    center_b, radius_b = goal_b
                    dist_to_b = float(np.linalg.norm(center_b - curr_pt))
                    if dist_to_b <= radius_b:
                        players_near_b += 1

        density_a = total_players >= 4 and players_near_a >= total_players * self.half_density_threshold
        density_b = total_players >= 4 and players_near_b >= total_players * self.half_density_threshold
        density_a_release = total_players >= 4 and players_near_a < total_players * self.density_release_threshold
        density_b_release = total_players >= 4 and players_near_b < total_players * self.density_release_threshold
        if self.critical_active_reason_key == "pressure":
            if self.critical_active_side == "A" and pressure_a:
                density_a = False
            elif self.critical_active_side == "B" and pressure_b:
                density_b = False

        def can_emit(side, reason_key):
            if self.critical_active_side == side and self.critical_active_reason_key == reason_key:
                return False
            if reason_key == "half_density":
                if side == "A" and self.density_active_a:
                    return False
                elif side == "B" and self.density_active_b:
                    return False
            if reason_key == "pressure":
                if side == "A" and self.pressure_active_a:
                    return False
                elif side == "B" and self.pressure_active_b:
                    return False
            if reason_key == "pressure" and self.critical_active_side is not None:
                if self.critical_active_reason_key == "pressure" and self.critical_active_side != side:
                    if current_time < self.pressure_active_until:
                        return False
                    if self.critical_active_side == "A" and pressure_a:
                        return False
                    if self.critical_active_side == "B" and pressure_b:
                        return False
                if current_time - self.last_pressure_switch_time < self.pressure_switch_cooldown:
                    return False
            if side == self.last_critical_side and current_time - self.last_critical_time < self.critical_cooldown:
                return False
            return True

        def emit(side, reason_key, reason_text, log_text, set_active):
            self.last_critical_time = current_time
            self.last_critical_side = side
            self.last_critical_reason = reason_text
            if set_active:
                self.critical_active_side = side
                self.critical_active_reason_key = reason_key
                if reason_key == "pressure":
                    self.pressure_active_until = current_time + self.pressure_release_seconds
                    self.last_pressure_switch_time = current_time
                    if side == "A":
                        self.pressure_active_a = True
                    else:
                        self.pressure_active_b = True
                elif reason_key == "half_density":
                    if side == "A":
                        self.density_active_a = True
                    else:
                        self.density_active_b = True
            time_str = str(timedelta(seconds=int(current_time)))
            self.critical_log.append(f"KRITIK AN - {side} [{time_str}] {reason_text}")
            if self.on_critical:
                try:
                    self.on_critical(time_str, side, reason_text)
                except Exception:
                    pass
            print(log_text)
            return side

        if pressure_a_release:
            self.pressure_active_a = False
        if pressure_b_release:
            self.pressure_active_b = False
        if density_a_release:
            self.density_active_a = False
        if density_b_release:
            self.density_active_b = False

        if self.critical_active_reason_key == "pressure":
            if current_time < self.pressure_active_until:
                pass
            elif self.critical_active_side == "A" and not pressure_a:
                self.critical_active_side = None
                self.critical_active_reason_key = None
                self.pressure_active_until = 0
            elif self.critical_active_side == "B" and not pressure_b:
                self.critical_active_side = None
                self.critical_active_reason_key = None
                self.pressure_active_until = 0
        elif self.critical_active_reason_key == "half_density":
            if self.critical_active_side == "A" and density_a_release:
                self.critical_active_side = None
                self.critical_active_reason_key = None
            elif self.critical_active_side == "B" and density_b_release:
                self.critical_active_side = None
                self.critical_active_reason_key = None

        if pressure_a and can_emit("A", "pressure"):
            reason_text = f"pressure fast:{runners_a_fast} mid:{runners_a_mid}"
            return emit("A", "pressure", reason_text, f"[KRITIK] A pressure at {int(current_time)}s ({runners_a_fast} fast, {runners_a_mid} mid)", True)
        if pressure_b and can_emit("B", "pressure"):
            reason_text = f"pressure fast:{runners_b_fast} mid:{runners_b_mid}"
            return emit("B", "pressure", reason_text, f"[KRITIK] B pressure at {int(current_time)}s ({runners_b_fast} fast, {runners_b_mid} mid)", True)

        if ball_entry_a or ball_entry_b:
            side = "A" if ball_entry_a else "B"
            if can_emit(side, "fast_ball_entry"):
                reason_text = "fast_ball_entry"
                return emit(side, "fast_ball_entry", reason_text, f"[KRITIK] {side} fast ball entry at {int(current_time)}s", True)
        if density_a and can_emit("A", "half_density"):
            reason_text = f"half_density {players_near_a}/{total_players}"
            return emit("A", "half_density", reason_text, f"[KRITIK] A density at {int(current_time)}s ({players_near_a}/{total_players} players)", True)
        if density_b and can_emit("B", "half_density"):
            reason_text = f"half_density {players_near_b}/{total_players}"
            return emit("B", "half_density", reason_text, f"[KRITIK] B density at {int(current_time)}s ({players_near_b}/{total_players} players)", True)
        return None

    def save_critical_frame(self, frame, time_sec: float, label: str):
        self.critical_save_dir.mkdir(parents=True, exist_ok=True)
        time_int = int(time_sec)
        filename = f"t{time_int:06d}s_f{self.frame_count:06d}_{label.replace(' ', '_')}.png"
        save_path = self.critical_save_dir / filename
        bordered = cv2.copyMakeBorder(frame, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(0, 0, 255))
        cv2.putText(bordered, f"KRITIK AN {label} @ {time_sec:.2f}s", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imwrite(str(save_path), bordered)
        print(f"[CRITICAL] Saved frame {save_path} at {time_sec:.2f}s")

    def is_point_in_goal_area(self, point: np.ndarray, goal_mask, goal_points) -> bool:
        x = int(point[0])
        y = int(point[1])
        if goal_mask is not None:
            if 0 <= y < goal_mask.shape[0] and 0 <= x < goal_mask.shape[1]:
                return bool(goal_mask[y, x])
            return False
        if goal_points and len(goal_points) >= 4:
            xs = [p[0] for p in goal_points]
            ys = [p[1] for p in goal_points]
            return min(xs) <= x <= max(xs) and min(ys) <= y <= max(ys)
        return False

    def get_goal_box_size(self, goal_points):
        if goal_points and len(goal_points) >= 4:
            xs = [p[0] for p in goal_points]
            ys = [p[1] for p in goal_points]
            return float(max(xs) - min(xs)), float(max(ys) - min(ys))
        return None, None

    def ball_entered_goal_fast(self, goal_mask, goal_points) -> bool:
        if len(self.ball_trail) < 3:
            return False
        window = min(int(self.fps * 3), len(self.ball_trail))
        if window < 3:
            return False
        curr_pt = np.array(self.ball_trail[-1], dtype=np.float32)
        prev_pt = np.array(self.ball_trail[-window], dtype=np.float32)
        if not self.is_point_in_goal_area(curr_pt, goal_mask, goal_points):
            return False
        if self.is_point_in_goal_area(prev_pt, goal_mask, goal_points):
            return False

        total_distance = 0.0
        for i in range(len(self.ball_trail) - window, len(self.ball_trail) - 1):
            pt1 = np.array(self.ball_trail[i], dtype=np.float32)
            pt2 = np.array(self.ball_trail[i + 1], dtype=np.float32)
            total_distance += float(np.linalg.norm(pt2 - pt1))

        goal_w, goal_h = self.get_goal_box_size(goal_points)
        if goal_w is None or goal_h is None:
            if self.last_frame_shape:
                h, w = self.last_frame_shape[:2]
                goal_w = goal_h = max(w, h) * 0.15
            else:
                goal_w = goal_h = 100.0
        speed_threshold = max(0.6 * max(goal_w, goal_h), 40.0)
        return total_distance >= speed_threshold

    def get_goal_center_and_radius(self, goal_points):
        if not goal_points or len(goal_points) < 4:
            return None
        xs = [p[0] for p in goal_points]
        ys = [p[1] for p in goal_points]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        center = np.array([(min_x + max_x) / 2, (min_y + max_y) / 2], dtype=np.float32)
        radius = max(max_x - min_x, max_y - min_y) * 3.6
        return center, radius

    def draw_scoreboard(self, frame):
        return frame

    def print_summary(self):
        print("\n" + "=" * 60)
        print("ANALYSIS SUMMARY - DUAL GOALS")
        print("=" * 60)
        print(f"Frames Processed: {self.frame_count}")
        print(f"Video Duration: {str(timedelta(seconds=int(self.frame_count / self.fps)))}")
        print(f"Players Tracked: {len(self.player_trails)}")
        print(f"Ball Tracking ID: {self.ball_tracker_id}")
        if self.goals_log:
            print("\nGOAL TIMELINE:")
            for goal in self.goals_log:
                print(f"   {goal}")
        else:
            print("\nWARNING: No goals detected")
        print("=" * 60)


def main():
    """Launch simple UI for video selection and playback (YOLO-World only)."""
    import threading
    import queue
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except ImportError:
        print("[ERROR] tkinter not available. Please install it or run via CLI.")
        return

    app = tk.Tk()
    app.title("Football Analyzer")
    app.geometry("520x340")

    video_path_var = tk.StringVar()
    default_model_path = str(ensure_world_model())
    model_path_var = tk.StringVar(value=default_model_path)
    status_var = tk.StringVar(value="Select video and press Play")

    critical_queue = queue.Queue()

    def pick_model():
        path = filedialog.askopenfilename(title="Select model (.pt)", filetypes=[("PyTorch", "*.pt"), ("All files", "*.*")])
        if path:
            model_path_var.set(path)

    def pick_video():
        path = filedialog.askopenfilename(title="Select video", filetypes=[("Video files", "*.mp4;*.avi;*.mov;*.mkv"), ("All files", "*.*")])
        if path:
            video_path_var.set(path)

    def on_critical(time_str, side, reason):
        critical_queue.put(f"[{time_str}] {side} - {reason}")

    def run_analysis():
        path = video_path_var.get()
        model_path = model_path_var.get().strip() or str(ensure_world_model())
        model_path_var.set(model_path)
        if not path:
            messagebox.showerror("Missing video", "Please select a video file.")
            return
        status_var.set("Loading YOLO-World model and starting...")
        critical_list.delete(0, tk.END)

        def worker():
            def set_status_safe(msg):
                app.after(0, lambda: status_var.set(msg))

            analyzer = FootballAnalyzer()
            analyzer.use_roboflow = False
            analyzer.use_preview = False
            analyzer.on_critical = on_critical
            if not analyzer.load_model(model_path, use_roboflow_inference=False):
                critical_queue.put("[ERROR] Model load failed")
                set_status_safe("Model load failed")
                return
            if not analyzer.select_video_direct(path):
                critical_queue.put("[ERROR] Video open failed")
                set_status_safe("Video open failed")
                return
            set_status_safe("Running... press Q in video window to stop")
            analyzer.process_video()
            critical_queue.put("[DONE] Analysis finished")
            set_status_safe("Finished")

        threading.Thread(target=worker, daemon=True).start()

    def poll_queue():
        while not critical_queue.empty():
            msg = critical_queue.get()
            critical_list.insert(tk.END, msg)
            critical_list.see(tk.END)
        app.after(200, poll_queue)

    padding = {"padx": 10, "pady": 5, "sticky": "ew"}
    app.columnconfigure(0, weight=1)
    app.columnconfigure(1, weight=1)

    tk.Label(app, text="Model (YOLO-World)").grid(row=0, column=0, **padding)
    tk.Entry(app, textvariable=model_path_var).grid(row=0, column=1, **padding)
    tk.Button(app, text="Browse", command=pick_model).grid(row=0, column=2, padx=10, pady=5)

    tk.Label(app, text="Video").grid(row=1, column=0, **padding)
    tk.Entry(app, textvariable=video_path_var).grid(row=1, column=1, **padding)
    tk.Button(app, text="Browse", command=pick_video).grid(row=1, column=2, padx=10, pady=5)

    tk.Button(app, text="Play", command=run_analysis, bg="#4caf50", fg="white").grid(row=2, column=0, columnspan=3, padx=10, pady=8, sticky="ew")

    tk.Label(app, textvariable=status_var, fg="blue").grid(row=3, column=0, columnspan=3, **padding)
    tk.Label(app, text="Critical Moments (s)").grid(row=4, column=0, columnspan=3, **padding)

    critical_list = tk.Listbox(app, height=10)
    critical_list.grid(row=5, column=0, columnspan=3, padx=10, pady=5, sticky="nsew")
    app.rowconfigure(5, weight=1)

    poll_queue()
    app.mainloop()


if __name__ == "__main__":
    main()
