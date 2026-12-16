"""Draw a circle in front of the camera and play a random animation."""
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
FOREST_VIDEO_PATH = SCRIPT_DIR / "looping video.mp4"
VIDEOS = sorted(
    path
    for path in SCRIPT_DIR.glob("*.mp4")
    if path.name.lower() != FOREST_VIDEO_PATH.name.lower()
)
WINDOW_NAME = "CameraTrack Vision"
CALIBRATION_WINDOW_NAME = "Calibration"
TIP_SMOOTHING = 0.30

# Define HSV color range for your wand tip (tune these values based on your lighting and wand color)
# Default global colors (will be updated by calibration)
LOWER_COLOR = np.array([75, 80, 80])
UPPER_COLOR = np.array([105, 255, 255])

# Globals for calibration
hsv_frame = None
sampled_hsv = None

def pick_color(event, x, y, flags, param):
    global sampled_hsv
    if event == cv2.EVENT_LBUTTONDOWN and hsv_frame is not None:
        # Sample the HSV value of the clicked pixel
        sampled_hsv = hsv_frame[y, x]

def calibrate_wand_color():
    global LOWER_COLOR, UPPER_COLOR, hsv_frame, sampled_hsv
    
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    cv2.namedWindow(CALIBRATION_WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(CALIBRATION_WINDOW_NAME, pick_color)
    sampled_hsv = None

    print("\n--- CALIBRATION MODE ---")
    print("1. Hold your wand up to the camera.")
    print("2. Click on the brightly colored tip of your wand on the screen.")
    print("3. Press 'Enter' or 'Space' to save and exit, or 'Q' to cancel.")

    try:
        while True:
            success, frame = camera.read()
            if not success:
                break
            
            frame = cv2.flip(frame, 1)
            hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

            # If a color was clicked, calculate the range and preview the mask
            if sampled_hsv is not None:
                h, s, v = sampled_hsv
                # Create a dynamic range around the clicked color
                lower_h = max(0, h - 15)
                upper_h = min(179, h + 15)
                
                # Demand high saturation and brightness so it ignores shadows
                lower_s = max(50, s - 60)
                lower_v = max(50, v - 60)
                
                LOWER_COLOR = np.array([lower_h, lower_s, lower_v])
                UPPER_COLOR = np.array([upper_h, 255, 255])

                # Show the live mask in the corner as a preview
                mask = cv2.inRange(hsv_frame, LOWER_COLOR, UPPER_COLOR)
                preview = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), (160, 120))
                frame[0:120, 0:160] = preview
                
                cv2.putText(frame, f"HSV Picked: {h}, {s}, {v}", (170, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, "Mask preview top-left. Press ENTER to save.", (170, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Click your wand tip to sample its color", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            cv2.imshow(CALIBRATION_WINDOW_NAME, frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key in [13, 32]: # Enter or Space
                if sampled_hsv is not None:
                    print(f"Calibration saved! Bounds set to: Lower {LOWER_COLOR}, Upper {UPPER_COLOR}")
                break
            if key == ord('q'):
                print("Calibration cancelled. Using previous bounds.")
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

def get_wand_tip(frame: np.ndarray) -> tuple[tuple[int, int] | None, bool]:
    """Convert frame to HSV, threshold for the wand color, and find the centroid."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, False

    largest_contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest_contour) < 10:
        return None, False

    moments = cv2.moments(largest_contour)
    if moments["m00"] == 0:
        return None, False

    cx = int(moments["m10"] / moments["m00"])
    cy = int(moments["m01"] / moments["m00"])
    return (cx, cy), True


def is_closed_loop(stroke: list[tuple[int, int]], threshold_ratio=0.15) -> bool:
    # Require a minimum number of points so slow strokes don't trigger early
    if len(stroke) < 30:
        return False
        
    stroke_arr = np.array(stroke)
    min_x, min_y = np.min(stroke_arr, axis=0)
    max_x, max_y = np.max(stroke_arr, axis=0)
    bounding_diagonal = np.linalg.norm([max_x - min_x, max_y - min_y])
    
    # Require the shape to be large enough to be a deliberate spell
    if bounding_diagonal < 50: 
        return False

    end_point = np.array(stroke[-1])
    
    # Check distance to the first 2 points (allows slight overshoot, prevents premature closure)
    start_points = np.array(stroke[:2])
    distances = np.linalg.norm(start_points - end_point, axis=1)
    min_distance = np.min(distances)
        
    return (min_distance / bounding_diagonal) < threshold_ratio


def check_circularity(stroke: list[tuple[int, int]]) -> float:
    contour = np.array(stroke, dtype=np.int32)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return 0.0

    return (4 * np.pi * area) / (perimeter ** 2)


def get_polygon_vertices(stroke: list[tuple[int, int]]) -> int:
    contour = np.array(stroke, dtype=np.int32)
    perimeter = cv2.arcLength(contour, True)
    epsilon = 0.04 * perimeter
    approx = cv2.approxPolyDP(contour, epsilon, True)
    return len(approx)


def classify_stroke(stroke: list[tuple[int, int]]) -> str:
    if not is_closed_loop(stroke):
        return "incomplete"
        
    contour = np.array(stroke, dtype=np.int32)
    area = cv2.contourArea(contour)
    
    # Require a decent physical area for the shape
    if area < 1000:
        return "too_small"
        
    circularity = check_circularity(stroke)
    
    # Require a high circularity score for a "decent circle"
    if circularity > 0.80:
        return "circle"
        
    return "unknown"


def stroke_diameter(points: list[tuple[int, int]]) -> float:
    """Return the larger bounding-box dimension of a drawn stroke."""
    coordinates = np.asarray(points, dtype=np.int32)
    width = int(coordinates[:, 0].max() - coordinates[:, 0].min())
    height = int(coordinates[:, 1].max() - coordinates[:, 1].min())
    return float(max(width, height))


def video_for_circle(mode: str, points: list[tuple[int, int]]) -> Path:
    """Choose a clip for a circle in random or ten-level size rule mode."""
    if not VIDEOS:
        raise RuntimeError("No animation videos were found in the project folder.")

    if mode == "random":
        return random.choice(VIDEOS)

    diameter = stroke_diameter(points)
    level = min(len(VIDEOS), max(1, int(diameter / (640 / len(VIDEOS))) + 1))
    return VIDEOS[level - 1]


def choose_mode() -> str:
    """Ask which playback mode to use, or default for non-interactive runs."""
    if len(sys.argv) > 1:
        choice = sys.argv[1].strip().lower()
        modes = {"1": "random", "random": "random", "2": "rule", "rule": "rule", "3": "video", "video": "video"}
        if choice in modes:
            return modes[choice]

    if not sys.stdin.isatty():
        print("Non-interactive session detected; defaulting to random mode.")
        return "random"

    while True:
        print("Choose a mode:")
        print("  1. Random mode  - every circle plays a random video")
        print("  2. Rule mode    - circle size selects vid1 through vid10")
        print("  3. Video mode   - play vid1 through vid10 in order")
        choice = input("Mode (1/2/3): ").strip().lower()
        modes = {"1": "random", "random": "random", "2": "rule", "rule": "rule", "3": "video", "video": "video"}
        if choice in modes:
            return modes[choice]
        print("Please enter 1, 2, or 3.")


def fit_video_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale to fill the display area, then crop the excess from the center."""
    frame_height, frame_width = frame.shape[:2]
    scale = max(width / frame_width, height / frame_height)
    resized_width = round(frame_width * scale)
    resized_height = round(frame_height * scale)
    resized = cv2.resize(frame, (resized_width, resized_height))
    x_start = (resized_width - width) // 2
    y_start = (resized_height - height) // 2
    return resized[y_start:y_start + height, x_start:x_start + width]


def get_ffplay_path() -> str | None:
    """Resolve ffplay from the system or the bundled imageio-ffmpeg install."""
    ffplay = shutil.which("ffplay")
    if ffplay:
        return ffplay

    ffmpeg_dir = Path(__file__).resolve().parent
    ffplay_name = "ffplay.exe" if os.name == "nt" else "ffplay"
    for base in (
        ffmpeg_dir,
        Path(os.environ.get("ProgramFiles", "")),
        Path(os.environ.get("ProgramFiles(x86)", "")),
    ):
        if not str(base):
            continue
        candidate = base / ffplay_name
        if candidate.exists():
            return str(candidate)
    return None


def play_video(video_path: Path) -> None:
    """Play one animation with its original audio and return to the camera when it ends."""
    if not video_path.exists():
        print(f"Video not found: {video_path}")
        return

    ffplay_path = get_ffplay_path()
    if ffplay_path is None:
        print(
            "ffplay was not found. Install imageio-ffmpeg or ffmpeg to enable the jumpscare audio. "
            "Falling back to the silent OpenCV playback."
        )
        video = cv2.VideoCapture(str(video_path))
        if not video.isOpened():
            print(f"Could not open video: {video_path}")
            return

        while True:
            success, frame = video.read()
            if not success:
                break
            cv2.imshow(WINDOW_NAME, fit_video_frame(frame, 640, 480))
            if cv2.waitKey(30) & 0xFF == ord("q"):
                video.release()
                raise KeyboardInterrupt
        video.release()
        return

    print(f"Playing with audio: {video_path.name}")
    subprocess.run(
        [
            ffplay_path,
            "-autoexit",
            "-hide_banner",
            "-loglevel",
            "error",
            "-volume",
            "100",
            "-fs",
            "-window_title",
            WINDOW_NAME,
            str(video_path),
        ],
        check=False,
    )


def main() -> None:
    board_width, board_height = 640, 480

    if not VIDEOS:
        raise FileNotFoundError(
            "No animation videos were found. Add at least one .mp4 file "
            "besides the looping background video."
        )
    
    # Open webcam for wand tracking
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Could not open the camera.")

    # Open the dark forest background video
    if not FOREST_VIDEO_PATH.is_file():
        camera.release()
        raise FileNotFoundError(f"Could not find forest video at: {FOREST_VIDEO_PATH}")
        
    forest_cap = cv2.VideoCapture(str(FOREST_VIDEO_PATH))
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN,
    )

    stroke: list[tuple[int, int]] = []
    smoothed_tip: np.ndarray | None = None

    try:
        while True:
            # 1. Read webcam frame ONLY for tracking the wand
            success, cam_frame = camera.read()
            if not success:
                break
            cam_frame = cv2.flip(cam_frame, 1)
            cam_frame = cv2.resize(cam_frame, (board_width, board_height))

            # 2. Read forest video frame for the visual display
            ret_forest, forest_frame = forest_cap.read()
            if not ret_forest:
                # Loop the forest video back to the beginning automatically
                forest_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret_forest, forest_frame = forest_cap.read()
                if not ret_forest:
                    break
            forest_frame = cv2.resize(forest_frame, (board_width, board_height))

            # Track wand tip using the webcam frame
            tip, currently_drawing = get_wand_tip(cam_frame)

            if currently_drawing and tip and 0 <= tip[0] < board_width and 0 <= tip[1] < board_height:
                point = np.array(tip, dtype=np.float32)
                if smoothed_tip is None:
                    smoothed_tip = point
                else:
                    smoothed_tip += TIP_SMOOTHING * (point - smoothed_tip)
                
                draw_tip = tuple(np.round(smoothed_tip).astype(int))
                
                # Only add points if the wand has moved sufficiently (reduces noise)
                if not stroke or np.linalg.norm(smoothed_tip - np.array(stroke[-1])) > 3:
                    stroke.append(draw_tip)

                # --- INSTANT RANDOM VIDEO TRIGGER ---
                # Continuously check the stroke as it's being drawn
                if len(stroke) > 20: 
                    shape = classify_stroke(stroke)
                    if shape == "circle":
                        video_path = random.choice(VIDEOS)
                        print(f"Magical circle completed! Playing: {video_path.name}")
                        
                        # Clear stroke immediately to prevent double-triggering
                        stroke.clear()
                        smoothed_tip = None
                        
                        # Refresh the display once before freezing for the video
                        cv2.imshow(WINDOW_NAME, forest_frame)
                        cv2.waitKey(1)
                        
                        # Trigger the video playback
                        play_video(video_path)
            else:
                # If wand is lost temporarily, you can decide whether to keep or fade the stroke
                pass

            # 3. Draw a glowing magical trail onto the forest video frame
            if len(stroke) > 1:
                points = np.array(stroke, dtype=np.int32)
                
                # Create a multi-layered glow effect (Outer soft glow + Bright inner core)
                overlay = forest_frame.copy()
                cv2.polylines(overlay, [points], False, (255, 150, 50), 10)  # Outer magical glow (Cyan/Blue or Gold)
                cv2.addWeighted(overlay, 0.5, forest_frame, 0.5, 0, forest_frame) # Blend glow transparency
                
                # Inner sharp core line
                cv2.polylines(forest_frame, [points], False, (255, 255, 255), 2)

            # # Display instructions on top of the forest scene
            # cv2.putText(forest_frame, "Cast your spell! | C: clear | Q: quit", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 220, 255), 2)
            
            # Show the forest background video with the spell overlay instead of the webcam
            cv2.imshow(WINDOW_NAME, forest_frame)
            
            key = cv2.waitKey(30) & 0xFF  # ~30ms delay helps pace the video playback speed
            if key == ord("q"):
                break
            if key == ord("c"):
                stroke.clear()
                smoothed_tip = None
    finally:
    # Cleanup
        camera.release()
        forest_cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    while True:
        print("\n=== MAGIC WAND TRACKER ===")
        print("1. Run Wand Tracking (Dark Forest)")
        print("2. Calibrate Wand Color")
        print("3. Exit")
        
        choice = input("Enter option (1, 2, or 3): ").strip()
        
        if choice == "1":
            print("Starting wand tracker...")
            main() # This calls your existing dark forest tracking loop
        elif choice == "2":
            calibrate_wand_color()
        elif choice == "3" or choice.lower() == "q":
            print("Exiting...")
            break
        else:
            print("Invalid selection. Please enter 1, 2, or 3.")