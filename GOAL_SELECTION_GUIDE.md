# 4-Point Goal Selection Guide

## Visual Feedback System

When selecting the goal area, you'll see:

### On Mouse Events
- **LEFT-CLICK**: Adds a point
  - Black circle appears (8px radius)
  - White border shows point clearly
  - Number (1-4) appears above point
  - Green line connects to previous point

- **RIGHT-CLICK**: Removes last point
  - Last point disappears
  - Line to that point removed
  - Numbering updates automatically
  - Frame redraws without removed point

### Visual Elements

```
┌─────────────────────────────────┐
│  TOP-LEFT (1)          (2) TOP-RIGHT
│      •────────────────────•
│      │                    │
│      │    GOAL AREA       │
│      │                    │
│      •────────────────────•
│  BOTTOM-LEFT (4)    (3) BOTTOM-RIGHT
└─────────────────────────────────┘
```

Legend:
- `•` = Click point (black circle with white border)
- `─` = Green connecting line
- Numbers = Point sequence

## Step-by-Step Instructions

### 1. First Point (TOP-LEFT)
- Click the top-left corner of goal area
- You'll see: Black dot with "1" label

### 2. Second Point (TOP-RIGHT)
- Click the top-right corner
- You'll see: Line connects point 1 to point 2
- Labels update: "1" and "2"

### 3. Third Point (BOTTOM-RIGHT)
- Click the bottom-right corner
- You'll see: Line connects point 2 to point 3
- Labels update: "1", "2", "3"

### 4. Fourth Point (BOTTOM-LEFT)
- Click the bottom-left corner
- You'll see: Polygon closes automatically!
- All 4 corners connected with green lines
- Labels: "1", "2", "3", "4"

### 5. Confirm
- Press ENTER or wait for auto-confirm
- Analysis starts with your selected goal area

## Fixing Mistakes

### Wrong Point Added?
- **Right-click** to remove the last point
- Point disappears, polygon redraws
- Continue from previous point count

### Multiple Mistakes?
- Right-click multiple times
- Each click removes one point
- Can go back to start if needed

### Cancel Everything?
- Press **Q** or **ESC**
- Selection cancelled
- Restart the process

## Tips for Best Results

1. **Exact Corners**
   - Click as close to actual goal corners as possible
   - More accurate = better goal detection

2. **Natural Order**
   - Follow clockwise: TOP-LEFT → TOP-RIGHT → BOTTOM-RIGHT → BOTTOM-LEFT
   - Or counter-clockwise - either works
   - Important: Must form a valid polygon

3. **Large Enough Area**
   - Select entire goal including net
   - Don't make it too small
   - Ball must fit inside when scoring

4. **Consistent Frame**
   - Use the first video frame for selection
   - Ensure good lighting
   - Clear view of goal area

## What Happens After Selection

1. **Polygon Drawn**: Yellow polygon overlay on video
2. **Ball Tracking**: Ball position tracked continuously
3. **Goal Detection**: When ball center enters polygon = GOAL
4. **Score Updated**: Team score increases immediately
5. **Time Logged**: Goal time recorded

## Visual Confirmation During Analysis

- **Yellow Polygon**: Your selected goal area boundary
- **Orange Line**: Ball movement trail (30-frame history)
- **Green Box**: Detected objects (players, ball)
- **Top-Right Panel**: Live score display

## Example Session

```
FOOTBALL ANALYSIS TOOL - AI POWERED
================================================
Load Model? Y/n: 
✓ Model loaded successfully
Select Video? [file browser opens]
Video selected: match.mp4
================================================

GOAL AREA SELECTION - 4 POINTS
================================================
Please select the 4 corners of the GOAL area:
  1. TOP-LEFT corner
  2. TOP-RIGHT corner
  3. BOTTOM-RIGHT corner
  4. BOTTOM-LEFT corner

CLICK to add points | RIGHT-CLICK to remove | ENTER to finish
================================================

✓ Point 1 added: (150, 100)
✓ Point 2 added: (500, 100)
✓ Point 3 added: (500, 400)
✓ Point 4 added: (150, 400)

✓ Goal area selected with 4 points: [(150, 100), (500, 100), (500, 400), (150, 400)]

============================================================
STARTING VIDEO ANALYSIS
============================================================
FPS: 30
Total Frames: 900
Duration: 0:00:30
================================================
▶ Analysis started... (Press Q to stop)

⚽ GOAL! - [0:00:12]
⚽ GOAL! - [0:00:25]

[END] Video finished!

================================================
ANALYSIS SUMMARY
================================================
Total Goals: 2
Frames Processed: 900
Video Duration: 0:00:30

GOAL DETAILS:
   ⚽ GOAL! - [0:00:12]
   ⚽ GOAL! - [0:00:25]
================================================
```

## Troubleshooting

### Problem: Points Not Appearing
- **Solution**: Make sure you're clicking inside the video window
- Try clicking in a different location first
- Check if window is in focus

### Problem: Lines Not Connecting
- **Solution**: System redraws on each click
- Wait for visual update
- If stuck, right-click and retry

### Problem: Can't Select 4 Points
- **Solution**: Window may need resize
- The 4-point limit prevents continuing after 4
- Complete your 4 points then press ENTER

### Problem: Wrong Goal Area Selected
- **Solution**: Start over
- Press Q to cancel
- Run program again for new video

---

**Pro Tip**: For best results, zoom in on the video during selection for pixel-perfect accuracy!
