"""Prepare a YOLO-World detector focused on ball / player / soccer goal.
Run once:
    python make_yoloworld_model.py
Outputs:
    football_detector.pt (project root)
"""
from ultralytics import YOLOWorld

# 1) Download YOLO-World v2 small
model = YOLOWorld('yolov8s-worldv2.pt')

# 2) Set prompt classes
classes = ["ball", "player", "soccer goal"]
model.set_classes(classes)

# 3) Save optimized prompt-tuned model
model.save("football_detector.pt")

print("Model hazır: football_detector.pt")
