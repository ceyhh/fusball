"""
Extract frames from video for labeling and training
"""
import cv2
import os
from pathlib import Path

def extract_frames(video_path, output_folder, frame_interval=30):
    """
    Extract frames from video
    
    Args:
        video_path: Path to video file
        output_folder: Where to save frames
        frame_interval: Extract every N frames (default 30 = 1 frame per second at 30fps)
    """
    print("="*60)
    print("VIDEO TO FRAMES EXTRACTOR")
    print("="*60)
    
    # Create output folder
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return
    
    # Get video info
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"\n[VIDEO INFO]")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Duration: {duration:.2f} seconds")
    print(f"  Frame interval: {frame_interval} (1 frame every {frame_interval/fps:.2f} seconds)")
    print(f"  Expected frames: ~{total_frames // frame_interval}")
    
    print(f"\n[OUTPUT] {output_path}")
    print(f"\n[START] Extracting frames...")
    
    frame_count = 0
    saved_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save every N frames
        if frame_count % frame_interval == 0:
            output_file = output_path / f"frame_{saved_count:05d}.jpg"
            cv2.imwrite(str(output_file), frame)
            saved_count += 1
            
            # Progress indicator
            if saved_count % 10 == 0:
                progress = (frame_count / total_frames) * 100
                print(f"  Progress: {progress:.1f}% - Saved {saved_count} frames")
        
        frame_count += 1
    
    cap.release()
    
    print(f"\n[SUCCESS] Extracted {saved_count} frames")
    print(f"[NEXT STEPS]")
    print(f"  1. Upload frames to Roboflow: https://roboflow.com")
    print(f"  2. Label with segmentation (goal, player, ball)")
    print(f"  3. Export as COCO Segmentation format")
    print(f"  4. Run: python finetune_model.py")
    print("="*60)


if __name__ == "__main__":
    import sys
    
    # Get video path from user
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    else:
        video_path = input("Video path: ").strip().strip('"')
    
    # Get output folder
    if len(sys.argv) > 2:
        output_folder = sys.argv[2]
    else:
        output_folder = input("Output folder (default: extracted_frames): ").strip() or "extracted_frames"
    
    # Get frame interval
    if len(sys.argv) > 3:
        frame_interval = int(sys.argv[3])
    else:
        interval_input = input("Frame interval (default: 30 = 1 frame/sec): ").strip()
        frame_interval = int(interval_input) if interval_input else 30
    
    extract_frames(video_path, output_folder, frame_interval)
