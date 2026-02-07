"""
Football Analysis Tool - AI Powered
Desktop application for analyzing futsal matches recorded with fixed camera
OpenCV GUI Version - No Tcl/Tk Required!
Auto-installs dependencies in virtual environment
"""

import sys
import subprocess
from pathlib import Path
import os

def setup_venv_and_dependencies():
    """Automatically setup virtual environment and install dependencies"""
    venv_path = Path(__file__).parent / ".venv"
    venv_python = venv_path / "Scripts" / "python.exe"
    venv_pip = venv_path / "Scripts" / "pip.exe"
    
    # Check if we're already running in venv
    in_venv = hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    
    if not in_venv or not venv_python.exists():
        print("="*60)
        print("VIRTUAL ENVIRONMENT SETUP")
        print("="*60)
        
        # Create venv if it doesn't exist
        if not venv_path.exists():
            print("📦 Creating virtual environment...")
            try:
                subprocess.run([sys.executable, "-m", "venv", str(venv_path)], check=True)
                print("✅ Virtual environment created!")
            except subprocess.CalledProcessError as e:
                print(f"❌ ERROR: Failed to create venv: {e}")
                sys.exit(1)
        
        # Restart script with venv python if not already in it
        if not in_venv:
            print(f"🔄 Restarting with venv Python...")
            subprocess.run([str(venv_python), __file__] + sys.argv[1:])
            sys.exit(0)
    
    # Now we're in venv, check and install dependencies
    print("="*60)
    print("CHECKING DEPENDENCIES")
    print("="*60)
    
    required_packages = {
        'ultralytics': 'ultralytics',
        'supervision': 'supervision',
        'cv2': 'opencv-python',
        'numpy': 'numpy',
        'torch': 'torch torchvision --index-url https://download.pytorch.org/whl/cu118'
    }
    
    missing_packages = []
    torch_missing = False
    
    for module_name, package_name in required_packages.items():
        try:
            __import__(module_name)
            print(f"✅ {package_name.split()[0]} - installed")
        except ImportError:
            print(f"❌ {package_name.split()[0]} - missing")
            if module_name == 'torch':
                torch_missing = True
            else:
                missing_packages.append(package_name)
    
    if missing_packages or torch_missing:
        print(f"\n📦 Installing missing packages...")
        try:
            # Install regular packages
            if missing_packages:
                subprocess.run([str(venv_pip), "install"] + missing_packages, check=True)
            
            # Install PyTorch with CUDA support separately
            if torch_missing:
                print("📦 Installing PyTorch with CUDA support...")
                subprocess.run([str(venv_pip), "install", "torch", "torchvision", 
                              "--index-url", "https://download.pytorch.org/whl/cu118"], check=True)
            
            print("✅ All dependencies installed!")
        except subprocess.CalledProcessError as e:
            print(f"❌ ERROR: Failed to install packages: {e}")
            sys.exit(1)
    else:
        print("\n✅ All dependencies are already installed!")
    
    print("="*60)
    print()

# Run setup before importing dependencies
setup_venv_and_dependencies()

# Now import the required libraries
import cv2
import numpy as np
from datetime import timedelta
from ultralytics import YOLO
import supervision as sv
import time


class FootballAnalyzer:
    """Football Analysis Class"""
    
    def __init__(self):
        self.video_path = None
        self.model = None
        self.goal_roi = None
        self.goal_points_a = []  # 4 points for goal area A (TEAM A)
        self.goal_points_b = []  # 4 points for goal area B (TEAM B)
        self.field_lines = []  # Detected field lines
        self.team_a_score = 0
        self.team_b_score = 0
        self.last_goal_time = 0
        self.goal_cooldown = 5.0
        self.tracker = None
        self.frame_count = 0
        self.fps = 30
        self.goals_log = []
        self.ball_trail = []  # Ball tracking position list
        self.ball_tracker_id = None  # Current ball tracker ID
        self.white_ball_center = None  # White ball position (HSV detection)
        self.max_trail_length = 60  # Max trail points (increased)
        self.player_trails = {}  # Player tracking by ID {player_id: [(x,y), ...]}
        
    def enhance_frame(self, frame):
        """Video frame quality enhancement - maximum detail extraction"""
        try:
            # NO UPSCALING - Keep original coordinates for goal detection
            h, w = frame.shape[:2]
            
            # CLAHE with maximum parameters for detail extraction
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=8.0, tileGridSize=(2, 2))
            l = clahe.apply(l)
            enhanced = cv2.merge([l, a, b])
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
            
            # Advanced denoising - fixed for OpenCV 4.13+
            enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, h=12, templateWindowSize=7, searchWindowSize=21)
            
            # Bilateral filter - preserve edges, reduce noise
            enhanced = cv2.bilateralFilter(enhanced, 11, 100, 100)
            
            # Unsharp masking - stronger for more detail
            gaussian = cv2.GaussianBlur(enhanced, (0, 0), 1.5)
            enhanced = cv2.addWeighted(enhanced, 2.0, gaussian, -1.0, 0)
            
            # Adaptive sharpening - multiple passes for max detail
            kernel = np.array([[-2, -1, 0],
                              [-1, 1, 1],
                              [0, 1, 2]]) / 1.0
            sharpened = cv2.filter2D(enhanced, -1, kernel)
            enhanced = cv2.addWeighted(enhanced, 0.8, sharpened, 0.2, 0)
            
            # Gamma correction - stronger for better visibility
            gamma = 1.25
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
            enhanced = cv2.LUT(enhanced, table)
            
            # Contrast and brightness enhancement
            clahe2 = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(6, 6))
            enhanced_hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV).astype(np.float32)
            enhanced_hsv[:,:,2] = clahe2.apply(enhanced_hsv[:,:,2].astype(np.uint8))
            enhanced = cv2.cvtColor(enhanced_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
            
            return enhanced
        except Exception as e:
            print(f"WARNING: Frame enhancement error: {str(e)}")
            return frame
    
    def detect_device(self):
        """Detect if CUDA GPU is available"""
        try:
            import torch
            if torch.cuda.is_available():
                device = 'cuda'
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✅ GPU detected: {gpu_name}")
                print(f"✅ CUDA version: {torch.version.cuda}")
                return device
            else:
                print("ℹ️  No CUDA GPU detected")
                return 'cpu'
        except ImportError:
            print("ℹ️  PyTorch not found, using CPU")
            return 'cpu'
    
    def load_model(self, model_path=None):
        """Load model - using YOLOv8 Large for best accuracy with GPU/CPU auto-detection"""
        try:
            # Detect device (GPU/CPU)
            device = self.detect_device()
            print(f"🔧 Using device: {device.upper()}")
            
            if model_path and Path(model_path).exists():
                print(f"AI Model Loading: {model_path}")
                self.model = YOLO(model_path)
            else:
                print("AI Model Loading: YOLOv8 Large (maximum accuracy)...")
                # Use YOLOv8 Large for best detection
                self.model = YOLO("yolov8l.pt")
            
            # Set device for model
            self.model.to(device)
            
            print(f"SUCCESS: Model loaded on {device.upper()}!")
            return True
            
        except Exception as e:
            print(f"ERROR: Model load failed: {str(e)}")
            print("Falling back to YOLOv8 Medium...")
            try:
                device = self.detect_device()
                self.model = YOLO("yolov8m.pt")
                self.model.to(device)
                print("SUCCESS: Fallback model loaded!")
                return True
            except:
                try:
                    device = self.detect_device()
                    self.model = YOLO("yolov8n.pt")
                    self.model.to(device)
                    return True
                except:
                    return False
    
    def detect_white_ball(self, frame):
        """Detect white ball using HSV color filtering - more tolerant"""
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # White color in HSV - more tolerant thresholds
            lower_white = np.array([0, 0, 200])
            upper_white = np.array([180, 40, 255])
            
            mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Morphological operations - remove noise
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            
            # Find contours
            contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # Filter contours by area and circularity
                valid_contours = []
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    perimeter = cv2.arcLength(cnt, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * (area / (perimeter * perimeter))
                        # Ball can be extremely small on camera - maximum tolerance
                        if 30 < area < 7000 and circularity > 0.3:
                            valid_contours.append(cnt)
                
                if valid_contours:
                    # Get largest valid contour
                    largest = max(valid_contours, key=cv2.contourArea)
                    (x, y), radius = cv2.minEnclosingCircle(largest)
                    self.white_ball_center = (int(x), int(y))
                    return True
            
            return False
        except Exception as e:
            return False
    
    def detect_field_lines(self, frame):
        """Detect field lines using Hough Transform - improved"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Bilateral filter for edge preservation
            gray = cv2.bilateralFilter(gray, 9, 75, 75)
            
            # Apply Canny edge detection with stricter thresholds
            edges = cv2.Canny(gray, 80, 200)
            
            # Morphological operations to strengthen lines
            kernel = cv2.getStructuringElement(cv2.MORPH_LINE, (5, 5))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            # Hough Line Transform - stricter parameters
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, minLineLength=150, maxLineGap=15)
            
            if lines is not None:
                # Filter lines by length and angle (remove random noise)
                valid_lines = []
                for line in lines:
                    x1, y1, x2, y2 = line[0]
                    length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                    # Keep longer lines only
                    if length > 150:
                        valid_lines.append(line)
                
                if valid_lines:
                    self.field_lines = valid_lines
                    return True
            
            return False
        except Exception as e:
            return False
    
    def select_video_interactive(self):
        """Interactive video selection"""
        print("\n" + "="*60)
        print("VIDEO SELECTION")
        print("="*60)
        
        # Windows file picker
        try:
            import tkinter as tk
            from tkinter import filedialog
            
            root = tk.Tk()
            root.withdraw()
            
            video_path = filedialog.askopenfilename(
                title="Select Video File",
                filetypes=[
                    ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
                    ("All Files", "*.*")
                ]
            )
            root.destroy()
            
            if video_path:
                self.video_path = video_path
                print(f"SUCCESS: Video loaded: {Path(video_path).name}")
                return True
                
        except Exception as e:
            print(f"WARNING: File picker not available: {str(e)}")
        
        # Manual path input
        print("\nManual path input:")
        video_path = input("Enter full video path: ").strip().strip('"')
        
        if Path(video_path).exists():
            self.video_path = video_path
            print(f"SUCCESS: Video loaded: {Path(video_path).name}")
            return True
        else:
            print("ERROR: Video file not found!")
            return False
    
    def select_video_direct(self, video_path):
        """Direct video selection"""
        if Path(video_path).exists():
            self.video_path = video_path
            print(f"SUCCESS: Video loaded: {Path(video_path).name}")
            return True
        else:
            print(f"ERROR: Video file not found: {video_path}")
            return False
    
    def auto_detect_goal(self, frame):
        """Auto goal detection - improved"""
        print("\nDetecting goal areas automatically...")
        
        try:
            # Enhance frame
            enhanced_frame = self.enhance_frame(frame)
            
            # YOLO detection with low confidence
            results = self.model(enhanced_frame, verbose=False, conf=0.25)[0]
            class_names = results.names
            
            # Possible goal class names
            goal_keywords = ['goal', 'goalpost', 'net', 'pole', 'post']
            goal_boxes = []
            
            for class_id, class_name in class_names.items():
                if any(keyword in class_name.lower() for keyword in goal_keywords):
                    boxes = results.boxes
                    for box in boxes:
                        if int(box.cls[0]) == class_id:
                            x1, y1, x2, y2 = map(int, box.xyxy[0])
                            conf = float(box.conf[0])
                            goal_boxes.append((x1, y1, x2, y2, conf))
            
            # Select two highest confidence goals
            goal_boxes.sort(key=lambda x: x[4], reverse=True)
            
            if len(goal_boxes) >= 2:
                # First goal (usually left)
                x1, y1, x2, y2, conf1 = goal_boxes[0]
                self.goal_points_a = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                
                # Second goal (usually right)
                x1, y1, x2, y2, conf2 = goal_boxes[1]
                self.goal_points_b = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                
                print(f"SUCCESS: Both goals detected by AI")
                print(f"   Goal A: {self.goal_points_a} (conf: {conf1:.2f})")
                print(f"   Goal B: {self.goal_points_b} (conf: {conf2:.2f})")
                return True
            
            elif len(goal_boxes) == 1:
                x1, y1, x2, y2, conf = goal_boxes[0]
                self.goal_points_a = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
                print(f"INFO: Only one goal detected. Manual selection for Goal B needed...")
                return False
            
            print("INFO: Auto detection failed. Manual selection needed...")
            return False
            
        except Exception as e:
            print(f"WARNING: Goal detection error: {str(e)}")
            return False
    
    def detect_goal_from_white_lines(self, frame):
        """Automatically detect goal area from white lines/borders with enhanced sharpness"""
        try:
            # Sharpen frame first for better edge detection
            kernel_sharpen = np.array([[-1, -1, -1],
                                       [-1, 9, -1],
                                       [-1, -1, -1]])
            sharpened = cv2.filter2D(frame, -1, kernel_sharpen)
            
            # Convert to HSV for white detection
            hsv = cv2.cvtColor(sharpened, cv2.COLOR_BGR2HSV)
            
            # Detect white lines with more tolerance
            lower_white = np.array([0, 0, 180])
            upper_white = np.array([180, 60, 255])
            white_mask = cv2.inRange(hsv, lower_white, upper_white)
            
            # Morphological operations for stronger edge detection
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
            white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
            white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=2)
            
            # Edge detection for sharper boundaries
            edges = cv2.Canny(white_mask, 50, 150)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                return None
            
            # Get bounding rectangles of white areas
            rects = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 300:  # Lower threshold for smaller goals
                    x, y, w, h = cv2.boundingRect(cnt)
                    # Check if it's a reasonable goal shape (not too thin)
                    aspect_ratio = w / h if h > 0 else 0
                    if 0.3 < aspect_ratio < 4.0:  # Reasonable shape
                        rects.append((x, y, x+w, y+h, area))
            
            if not rects:
                return None
            
            # Sort by area (largest first) and return as 4-point polygon
            rects.sort(key=lambda r: r[4], reverse=True)
            x1, y1, x2, y2, _ = rects[0]
            
            return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
            
        except Exception as e:
            return None
    
    def detect_goal_from_field_lines(self, frame):
        """Detect goal at camera wall by finding where field lines converge"""
        try:
            # Detect field lines first
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Sharpen for better line detection
            kernel_sharpen = np.array([[-1, -1, -1],
                                       [-1, 9, -1],
                                       [-1, -1, -1]])
            sharpened = cv2.filter2D(gray, -1, kernel_sharpen)
            
            # Edge detection
            edges = cv2.Canny(sharpened, 50, 150)
            
            # Hough Line Transform
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 80, minLineLength=100, maxLineGap=20)
            
            if lines is None or len(lines) < 2:
                return None
            
            # Get frame dimensions
            h, w = frame.shape[:2]
            
            # Find vertical lines (sidelines)
            left_lines = []
            right_lines = []
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Calculate angle
                angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                
                # Vertical lines (70-110 degrees)
                if 70 < angle < 110:
                    if x1 < w // 3:  # Left third of frame
                        left_lines.append((x1, y1, x2, y2))
                    elif x1 > 2 * w // 3:  # Right third of frame
                        right_lines.append((x1, y1, x2, y2))
            
            if left_lines and right_lines:
                # Get the topmost points (closest to camera/wall)
                left_top_y = min([min(y1, y2) for x1, y1, x2, y2 in left_lines])
                right_top_y = min([min(y1, y2) for x1, y1, x2, y2 in right_lines])
                
                # Get average x positions
                left_x = int(np.mean([x1 for x1, y1, x2, y2 in left_lines]))
                right_x = int(np.mean([x1 for x1, y1, x2, y2 in right_lines]))
                
                # Create goal rectangle at camera wall (top of frame)
                top_y = int((left_top_y + right_top_y) / 2)
                bottom_y = top_y + int(h * 0.15)  # Goal height ~15% of frame
                
                return [(left_x, top_y), (right_x, top_y), (right_x, bottom_y), (left_x, bottom_y)]
            
            return None
            
        except Exception as e:
            return None
    
    def manual_goal_selection_4points(self, frame, goal_number=1):
        """Manual goal selection with 4 points (polygon)"""
        goal_letter = "A" if goal_number == 1 else "B"
        print(f"\n👆 GOAL {goal_letter} AREA SELECTION - 4 POINTS")
        print("="*60)
        print(f"Please select the 4 corners of GOAL {goal_letter}:")
        print("  1. TOP-LEFT corner")
        print("  2. TOP-RIGHT corner")
        print("  3. BOTTOM-RIGHT corner")
        print("  4. BOTTOM-LEFT corner")
        print("\nCLICK to add points | RIGHT-CLICK to remove last point | ENTER to finish")
        print("="*60)
        
        clone = frame.copy()
        goal_points = []
        window_name = f"SELECT GOAL {goal_letter} AREA (4 POINTS)"
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal clone
            
            # Left click - add point
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(goal_points) < 4:
                    goal_points.append((x, y))
                    print(f"✅ Point {len(goal_points)} added: ({x}, {y})")
                    
                    # Redraw
                    clone = frame.copy()
                    
                    # Draw all points
                    for i, point in enumerate(goal_points):
                        cv2.circle(clone, point, 8, (0, 0, 0), -1)  # Black circle
                        cv2.circle(clone, point, 8, (255, 255, 255), 2)  # White border
                        cv2.putText(clone, str(i+1), (point[0] + 12, point[1] - 8),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Draw lines connecting points
                    for i in range(len(goal_points) - 1):
                        cv2.line(clone, goal_points[i], goal_points[i+1], (0, 255, 0), 2)
                    
                    # Close polygon if 4 points
                    if len(goal_points) == 4:
                        cv2.line(clone, goal_points[-1], goal_points[0], (0, 255, 0), 2)
                    
                    cv2.imshow(window_name, clone)
            
            # Right click - remove last point
            elif event == cv2.EVENT_RBUTTONDOWN:
                if len(goal_points) > 0:
                    removed = goal_points.pop()
                    print(f"❌ Point removed: {removed}")
                    
                    # Redraw
                    clone = frame.copy()
                    
                    # Draw all remaining points
                    for i, point in enumerate(goal_points):
                        cv2.circle(clone, point, 8, (0, 0, 0), -1)
                        cv2.circle(clone, point, 8, (255, 255, 255), 2)
                        cv2.putText(clone, str(i+1), (point[0] + 12, point[1] - 8),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # Draw lines
                    for i in range(len(goal_points) - 1):
                        cv2.line(clone, goal_points[i], goal_points[i+1], (0, 255, 0), 2)
                    
                    # Close polygon if 4 points
                    if len(goal_points) == 4:
                        cv2.line(clone, goal_points[-1], goal_points[0], (0, 255, 0), 2)
                    
                    cv2.imshow(window_name, clone)
        
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        cv2.setMouseCallback(window_name, mouse_callback)
        cv2.imshow(window_name, clone)
        
        print("\nWaiting for 4 points... (Press ENTER when done or Q to cancel)")
        
        # Wait for points
        while len(goal_points) < 4:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # Q or ESC
                cv2.destroyWindow(window_name)
                return False
        
        print(f"✅ Goal {goal_letter} area selected with 4 points: {goal_points}")
        
        # Store based on goal number
        if goal_number == 1:
            self.goal_points_a = goal_points
        else:
            self.goal_points_b = goal_points
        
        # Show final selection
        cv2.waitKey(500)
        cv2.destroyWindow(window_name)
        
        return True
    
    def manual_goal_selection(self, frame):
        """Manual goal selection"""
        print("\nPlease select the goal area with mouse...")
        print("   (To select: left-click and drag)")
        print("   (Cancel: ESC | Confirm: SPACE or ENTER)")
        
        try:
            clone = frame.copy()
            cv2.namedWindow("Select Goal Area", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Select Goal Area", 1280, 720)
            
            self.goal_roi = cv2.selectROI("Select Goal Area", clone, fromCenter=False)
            cv2.destroyWindow("Select Goal Area")
            
            if self.goal_roi[2] > 0 and self.goal_roi[3] > 0:
                print(f"SUCCESS: Goal selected manually: {self.goal_roi}")
                return True
            else:
                print("ERROR: No valid area selected!")
                return False
        except Exception as e:
            print(f"ERROR: Goal selection failed: {str(e)}")
            return False
    
    def process_video(self):
        """Main video processing function"""
        if not self.video_path or not self.model:
            print("ERROR: Video or model not loaded!")
            return
        
        print("\n" + "="*60)
        print("STARTING VIDEO ANALYSIS")
        print("="*60)
        
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print("ERROR: Cannot open video!")
            return
        
        # Get video info
        self.fps = int(cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0:
            self.fps = 30
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / self.fps
        
        print(f"FPS: {self.fps}")
        print(f"Total Frames: {total_frames}")
        print(f"Duration: {str(timedelta(seconds=int(duration)))}")
        
        # Get first frame and detect goal
        ret, first_frame = cap.read()
        if not ret:
            print("ERROR: Cannot read first frame!")
            return
        
        # Goal detection - try multiple methods
        if not self.auto_detect_goal(first_frame):
            print("\nWARNING: Auto detection failed! Trying white line detection...\n")
            
            # Try detecting from white lines
            white_goal_a = self.detect_goal_from_white_lines(first_frame)
            if white_goal_a:
                self.goal_points_a = white_goal_a
                print(f"✅ Goal A detected from white lines: {self.goal_points_a}")
            else:
                # Try detecting from field line intersections (camera wall)
                field_goal = self.detect_goal_from_field_lines(first_frame)
                if field_goal:
                    self.goal_points_a = field_goal
                    print(f"✅ Goal A detected from field lines (camera wall): {self.goal_points_a}")
                else:
                    print("INFO: Automatic detection failed. Manual selection needed.\n")
                    if not self.manual_goal_selection_4points(first_frame, goal_number=1):
                        print("ERROR: Goal A selection failed!")
                        return False
        
        # Select Goal B if not auto-detected
        if not self.goal_points_b:
            print("\nNow select GOAL B (opposite side):\n")
            
            # Try white line detection for goal B
            white_goal_b = self.detect_goal_from_white_lines(first_frame)
            if white_goal_b and white_goal_b != self.goal_points_a:
                self.goal_points_b = white_goal_b
                print(f"✅ Goal B detected from white lines: {self.goal_points_b}")
            else:
                # Try field line detection for opposite goal
                field_goal_b = self.detect_goal_from_field_lines(first_frame)
                if field_goal_b and field_goal_b != self.goal_points_a:
                    self.goal_points_b = field_goal_b
                    print(f"✅ Goal B detected from field lines: {self.goal_points_b}")
                else:
                    if not self.manual_goal_selection_4points(first_frame, goal_number=2):
                        print("ERROR: Goal B selection failed!")
                        return False
        
        if (not self.goal_points_a or len(self.goal_points_a) < 4 or
            not self.goal_points_b or len(self.goal_points_b) < 4):
            print("ERROR: Invalid goal areas!")
            return False
        
        # Reset to start
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Initialize tracker
        self.tracker = sv.ByteTrack()
        self.frame_count = 0
        self.ball_trail = []
        
        print("\n▶️ Analysis started... (Press Q to stop)")
        print("="*60)
        
        # Display window
        window_name = "FOOTBALL ANALYSIS - Press Q to quit"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)
        
        # Processing loop
        while cap.isOpened():
            ret, frame = cap.read()
            
            if not ret:
                print("\n[END] Video finished!")
                break
            
            self.frame_count += 1
            
            # Process every 5th frame (performance)
            if self.frame_count % 5 == 0:
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Add scoreboard
                processed_frame = self.draw_scoreboard(processed_frame)
                
                # Display
                cv2.imshow(window_name, processed_frame)
                
                # Keyboard control
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q') or key == 27:
                    print("\n[STOP] Stopped by user")
                    break
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        
        # Summary
        self.print_summary()
    
    def process_frame(self, frame):
        """Process frame with enhanced ball detection"""
        try:
            # Enhance frame for better quality
            frame = self.enhance_frame(frame)
            
            # Detect field lines (for auto-goal calibration)
            self.detect_field_lines(frame)
            
            # White ball detection (HSV-based) - more accurate
            white_ball_detected = self.detect_white_ball(frame)
            
            # YOLO detection with higher confidence threshold to reduce noise
            results = self.model(frame, verbose=False, conf=0.55)[0]
            detections = sv.Detections.from_ultralytics(results)
            
            # ByteTrack for tracking
            if self.tracker and len(detections) > 0:
                detections = self.tracker.update_with_detections(detections)
            
            # Visualization
            box_annotator = sv.BoxAnnotator(thickness=2, color=sv.Color.from_hex("#00FF00"))
            label_annotator = sv.LabelAnnotator(
                text_thickness=2, 
                text_scale=0.8,
                text_color=sv.Color.from_hex("#FFFFFF"),
                text_padding=10
            )
            
            # Labels and tracking
            labels = []
            ball_detected = False
            ball_bbox = None
            
            for i, (bbox, class_id, tracker_id) in enumerate(zip(
                detections.xyxy,
                detections.class_id,
                detections.tracker_id if detections.tracker_id is not None else [None] * len(detections)
            )):
                class_name = self.model.names[class_id]
                
                # Ball tracking (from YOLO)
                if 'ball' in class_name.lower() or 'sports ball' in class_name.lower():
                    ball_detected = True
                    ball_bbox = bbox
                    self.ball_tracker_id = tracker_id
                    x1, y1, x2, y2 = bbox
                    ball_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                    
                    # Combine with white ball detection for more accurate tracking
                    if white_ball_detected and self.white_ball_center:
                        # Use weighted average of both detections
                        ball_center = (
                            int(0.6 * ball_center[0] + 0.4 * self.white_ball_center[0]),
                            int(0.6 * ball_center[1] + 0.4 * self.white_ball_center[1])
                        )
                    
                    # Add to ball trail
                    self.ball_trail.append(ball_center)
                    if len(self.ball_trail) > self.max_trail_length:
                        self.ball_trail.pop(0)
                    
                    # Check goal
                    self.check_goal(bbox)
                    
                    track_label = f"BALL #{tracker_id}" if tracker_id is not None else "BALL"
                    labels.append(track_label)
                
                # Player tracking - filter by size to avoid noise (more tolerant)
                elif 'person' in class_name.lower():
                    if tracker_id is not None:
                        x1, y1, x2, y2 = bbox
                        height = y2 - y1
                        width = x2 - x1
                        area = height * width
                        
                        # Filter: players can be extremely small on camera - maximum tolerance
                        # Avoid very small detections (noise)
                        if height > 15 and width > 8 and area > 200:
                            # Track player movement
                            if tracker_id not in self.player_trails:
                                self.player_trails[tracker_id] = []
                            
                            player_center = (int((x1 + x2) / 2), int((y1 + y2) / 2))
                            self.player_trails[tracker_id].append(player_center)
                            
                            # Keep only last 20 positions per player
                            if len(self.player_trails[tracker_id]) > 20:
                                self.player_trails[tracker_id].pop(0)
                            
                            track_label = f"P#{tracker_id}" if tracker_id is not None else "PLAYER"
                            labels.append(track_label)
                
                else:
                    labels.append(class_name)
            
            # Annotate detections
            annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)
            
            # Draw field lines only if detected and valid (stricter filtering)
            if self.field_lines is not None and len(self.field_lines) > 0:
                # Draw only the strongest, most prominent lines (top 5)
                for line in self.field_lines[:5]:
                    x1, y1, x2, y2 = line[0]
                    length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
                    # Only draw longer lines to avoid noise
                    if length > 200:
                        cv2.line(annotated_frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            
            # Draw ball trail (thicker and more visible - bright orange)
            if len(self.ball_trail) > 1:
                for i in range(len(self.ball_trail) - 1):
                    # Gradient thickness
                    thickness = max(2, int(5 * (i + 1) / len(self.ball_trail)))
                    cv2.line(annotated_frame, self.ball_trail[i], self.ball_trail[i + 1],
                            (0, 165, 255), thickness)  # Bright orange trail
            
            # Draw white ball detection marker - only if confident
            if self.white_ball_center and white_ball_detected:
                cv2.circle(annotated_frame, self.white_ball_center, 10, (255, 255, 255), 3)
                cv2.putText(annotated_frame, "W", (self.white_ball_center[0] - 5, self.white_ball_center[1] - 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw player trails (light blue) - only for valid players
            for player_id, trail in self.player_trails.items():
                # Only draw if trail has enough points
                if len(trail) > 3:
                    for i in range(len(trail) - 1):
                        thickness = max(1, int(2 * (i + 1) / len(trail)))
                        cv2.line(annotated_frame, trail[i], trail[i + 1],
                                (255, 100, 0), thickness)  # Blue trail
            
            # Draw Goal A (TEAM A) - Yellow
            if self.goal_points_a and len(self.goal_points_a) == 4:
                goal_polygon_a = np.array(self.goal_points_a, dtype=np.int32)
                cv2.polylines(annotated_frame, [goal_polygon_a], True, (0, 255, 255), 3)
                for i, point in enumerate(self.goal_points_a):
                    cv2.circle(annotated_frame, point, 7, (0, 255, 255), -1)
                cv2.putText(annotated_frame, "GOAL A", 
                           (self.goal_points_a[0][0], self.goal_points_a[0][1] - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            # Draw Goal B (TEAM B) - Magenta
            if self.goal_points_b and len(self.goal_points_b) == 4:
                goal_polygon_b = np.array(self.goal_points_b, dtype=np.int32)
                cv2.polylines(annotated_frame, [goal_polygon_b], True, (255, 0, 255), 3)
                for i, point in enumerate(self.goal_points_b):
                    cv2.circle(annotated_frame, point, 7, (255, 0, 255), -1)
                cv2.putText(annotated_frame, "GOAL B", 
                           (self.goal_points_b[0][0], self.goal_points_b[0][1] - 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
            
            # Time info
            current_time = self.frame_count / self.fps
            time_str = str(timedelta(seconds=int(current_time)))
            
            cv2.putText(annotated_frame, f"Time: {time_str} | Frame: {self.frame_count}",
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Detection status
            if ball_detected:
                cv2.putText(annotated_frame, "⚽ BALL TRACKED", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            return annotated_frame
            
        except Exception as e:
            print(f"WARNING: Frame processing error: {str(e)}")
            return frame
    
    def check_goal(self, ball_bbox):
        """Check goal - using 4-point polygon for both goals"""
        current_time = self.frame_count / self.fps
        if current_time - self.last_goal_time < self.goal_cooldown:
            return
        
        # Ball position
        x1, y1, x2, y2 = ball_bbox
        ball_center_x = (x1 + x2) / 2
        ball_center_y = (y1 + y2) / 2
        ball_point = np.array([ball_center_x, ball_center_y], dtype=np.float32)
        
        # Check Goal A (TEAM A)
        if self.goal_points_a and len(self.goal_points_a) >= 4:
            goal_polygon_a = np.array(self.goal_points_a, dtype=np.int32)
            is_inside_a = cv2.pointPolygonTest(goal_polygon_a, tuple(map(int, ball_point)), False)
            
            if is_inside_a >= 0:  # Inside or on edge
                self.last_goal_time = current_time
                self.team_a_score += 1
                time_str = str(timedelta(seconds=int(current_time)))
                goal_msg = f"⚽ GOAL! TEAM A - [{time_str}]"
                self.goals_log.append(goal_msg)
                print(goal_msg)
                return
        
        # Check Goal B (TEAM B)
        if self.goal_points_b and len(self.goal_points_b) >= 4:
            goal_polygon_b = np.array(self.goal_points_b, dtype=np.int32)
            is_inside_b = cv2.pointPolygonTest(goal_polygon_b, tuple(map(int, ball_point)), False)
            
            if is_inside_b >= 0:  # Inside or on edge
                self.last_goal_time = current_time
                self.team_b_score += 1
                time_str = str(timedelta(seconds=int(current_time)))
                goal_msg = f"⚽ GOAL! TEAM B - [{time_str}]"
                self.goals_log.append(goal_msg)
                print(goal_msg)
                return
    
    def draw_scoreboard(self, frame):
        """Draw scoreboard overlay with both teams"""
        h, w = frame.shape[:2]
        
        # Score panel
        panel_height = 180
        panel = np.zeros((panel_height, 400, 3), dtype=np.uint8)
        panel[:] = (20, 20, 20)  # Dark gray
        
        # Border
        cv2.rectangle(panel, (0, 0), (399, panel_height-1), (68, 68, 68), 3)
        
        # Title
        cv2.putText(panel, "LIVE SCORE - DUAL GOALS", (80, 28),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 170, 255), 2)
        
        # Score
        score_text = f"{self.team_a_score} - {self.team_b_score}"
        cv2.putText(panel, score_text, (130, 90),
                   cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 255, 100), 3)
        
        # Team names with colors
        cv2.putText(panel, "TEAM A", (50, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)  # Yellow
        cv2.putText(panel, "TEAM B", (280, 130),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)  # Magenta
        
        # Ball status
        ball_status = f"Ball: TRACKED #{self.ball_tracker_id}" if self.ball_trail else "Ball: SEARCHING"
        cv2.putText(panel, ball_status, (35, 165),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 1)
        
        # Player count
        player_count = len(self.player_trails)
        cv2.putText(panel, f"Players: {player_count}", (250, 165),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 200, 255), 1)
        
        # Place on top right corner
        frame[10:10+panel_height, w-410:w-10] = panel
        
        return frame
    
    def print_summary(self):
        """Analysis summary"""
        print("\n" + "="*60)
        print("ANALYSIS SUMMARY - DUAL GOALS")
        print("="*60)
        print(f"TEAM A Goals: {self.team_a_score}")
        print(f"TEAM B Goals: {self.team_b_score}")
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
        
        print("="*60)


def main():
    """Main function"""
    print("="*60)
    print("FOOTBALL ANALYSIS TOOL - AI POWERED")
    print("="*60)
    print("OpenCV Version - No Tcl/Tk Required!")
    print()
    
    analyzer = FootballAnalyzer()
    
    # Load model
    print("MODEL LOADING")
    print("-" * 60)
    model_input = input("Model path (.pt) - Press ENTER for default yolov8n\n(Example: C:\\model.pt or ENTER): ").strip()
    
    if not analyzer.load_model(model_input if model_input else None):
        print("\nERROR: Model not loaded. Exiting...")
        return
    
    # Select video
    print("\nVIDEO SELECTION")
    print("-" * 60)
    video_input = input("Video path or ENTER for file picker: ").strip()
    
    if video_input:
        if not analyzer.select_video_direct(video_input):
            return
    else:
        if not analyzer.select_video_interactive():
            return
    
    # Start analysis
    analyzer.process_video()
    
    print("\nAPPLICATION CLOSED. Goodbye!")


if __name__ == "__main__":
    main()
