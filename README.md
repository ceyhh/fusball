# ⚽ Fusball - AI-Powered Futsal Match Analysis

An AI-powered futsal video analysis application with semantic segmentation, automatic goal detection, player tracking, and advanced computer vision features.

## 🌟 Features

- ✅ **Auto Setup**: Virtual environment and all dependencies installed automatically on first run
- 🎯 **Goal Detection**: Automatic detection of both goals using multiple methods
- 🏃 **Player Tracking**: ByteTrack-based player ID assignment with movement trails
- ⚪ **Ball Tracking**: Dual system — YOLO segmentation + HSV white color detection
- 🎨 **Image Enhancement**: CLAHE, denoising, bilateral filtering, sharpening pipeline
- 🚀 **GPU Support**: Automatic CUDA acceleration if an NVIDIA GPU is available
- 🔍 **Semantic Segmentation**: Custom-trained YOLOv8 segmentation model
- 🕐 **Critical Moments**: Automatic extraction and saving of key events
- 🌍 **YOLO-World**: Open-vocabulary object detection support
- 🗂️ **Dataset Tools**: Scripts for active labeling, frame extraction, and dataset cleaning

## 📋 Requirements

- Python 3.8+
- (Optional) NVIDIA GPU + CUDA 11.8+ for accelerated processing

## 🚀 Quick Start

```bash
python main.py
```

On first run the program automatically:
1. Creates a virtual environment (`.venv`)
2. Installs all dependencies (PyTorch, Ultralytics, OpenCV, Supervision, etc.)
3. Detects available GPU/CPU
4. Launches the analysis interface

## 🎮 Usage

1. Run `python main.py`
2. Select a futsal video file
3. Define goal areas (automatic or manual)
4. Watch real-time analysis

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| **Q** / **ESC** | Stop analysis |
| **Left-Click** | Add goal point (manual mode) |
| **Right-Click** | Remove last point (manual mode) |

## 📊 Feature Details

### AI Models
- **Custom YOLOv8 Segmentation**: Trained on the custom futsal dataset (ball, player, goal)
- **YOLOv8-World**: Open-vocabulary detection for flexible object queries
- **Fallback chain**: Large → Medium → Small → Nano segmentation models
- **GPU Acceleration**: 5–10× faster with CUDA

### Ball Detection
- Dual pipeline: YOLO Segmentation + HSV white color filtering
- Tuned for very small balls (30–7000 px²)
- Circularity validation (>0.3)

### Player Tracking
- ByteTrack continuous ID tracking
- Minimum bounding box filter (15×8 px, 200 px²)
- Movement trail visualization (20-point history)

### Goal Detection Methods
1. **AI Model** — segmentation-based automatic detection
2. **White Lines** — HSV white post/line detection
3. **Field Lines** — side line intersection analysis
4. **Manual** — interactive 4-point polygon selection

## 🛠️ Technical Details

### Image Enhancement Pipeline
- CLAHE contrast enhancement (`clipLimit=8.0`)
- Fast Non-Local Means denoising
- Bilateral filtering
- Unsharp masking
- Gamma correction (γ = 1.25)
- Multi-pass sharpening

### Performance
- Frame-by-frame processing for maximum accuracy
- GPU: ~15–20 FPS | CPU: ~5–10 FPS

## 📁 Project Structure

```
fusball/
├── main.py                  # Main entry point (auto setup + GPU + segmentation)
├── main_opencv.py           # Lightweight OpenCV-only version
├── main_pyqt.py             # PyQt5 GUI version
├── main_demo.py             # Demo / quick-test version
├── train_segmentation.py    # Model training script
├── video_to_frames.py       # Frame extraction utility
├── find_halisaha.py         # Field-finder helper
├── clean_bad_labels.py      # Dataset label cleaner
├── make_yoloworld_model.py  # YOLO-World model builder
├── scripts/
│   ├── active_labeling_gui.py  # Active learning labeling GUI
│   └── list_halisaha.py        # Field listing utility
├── weights.pt               # Segmentation model weights
├── RUN.bat                  # Windows one-click launcher
└── README.md
```

## 🗃️ Dataset

The training dataset was created and annotated entirely by me and is publicly available on Roboflow Universe:

**[Halisaha Top Oyuncu Kale Dataseti](https://universe.roboflow.com/a-rzlzb/halisaha-top-oyuncu-kale-dataseti)**

It contains labeled images of futsal fields with three classes:
- `top` — ball
- `oyuncu` — player
- `kale` — goal

## 🔧 Manual Installation (Optional)

```bash
# Clone the repository
git clone https://github.com/ceyhh/fusball.git
cd fusball

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
source .venv/bin/activate    # Linux / macOS

# Install dependencies
pip install ultralytics supervision opencv-python numpy
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Run
python main.py
```

## 🎯 Usage Examples

```bash
# Full analysis
python main.py

# Demo / lightweight mode
python main_demo.py

# Windows quick launch
RUN.bat
```

## 📝 License

MIT License

## 👨‍💻 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 🐛 Bug Reports

Please report issues via [GitHub Issues](https://github.com/ceyhh/fusball/issues).

## 🎯 Roadmap

- [ ] Pass analysis and visualization
- [ ] Heatmap generation
- [ ] Video export with annotations
- [ ] Team formation analysis
- [ ] Live stream support
- [ ] Web interface
- [ ] Multi-camera support

## 📞 Contact

GitHub: [@ceyhh](https://github.com/ceyhh)

---

⭐ If you find this project useful, please consider giving it a star!