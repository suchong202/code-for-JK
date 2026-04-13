import os
import cv2

# ================================
# Configuration: Fill in your absolute paths here
# ================================
#VIDEO_DIR = r"G:\your_video_folder"       # ← Directory containing input videos (absolute path required)
#OUTPUT_DIR = r"G:\your_output_frames"     # ← Directory to save output frames (absolute path required)
# ================================

VIDEO_DIR = r"G:\paper\acupuncture_project\utils\p_input"
OUTPUT_DIR = r"G:\paper\acupuncture_project\utils\p_output"

def extract_frames(video_path, save_dir):
    """Extract continuous frames from a single video and save as JPG images"""
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {video_path}")
        return

    frame_count = 0
    success = True

    while success:
        success, frame = cap.read()
        if not success:
            break

        # Naming format: image_00001.jpg
        filename = f"image_{frame_count + 1}.jpg"
        save_path = os.path.join(save_dir, filename)

        cv2.imwrite(save_path, frame)
        frame_count += 1

    cap.release()
    print(f"[OK] {os.path.basename(video_path)} exported {frame_count} frames → {save_dir}")


def process_all_videos(video_dir, output_dir):
    """Iterate through MP4 videos in the folder and extract frames from each"""
    video_files = [f for f in os.listdir(video_dir) if f.lower().endswith(".mp4")]

    if not video_files:
        print("[WARN] No mp4 videos found")
        return

    for video_name in video_files:
        video_path = os.path.join(video_dir, video_name)

        # Create a separate folder for each video
        base_name = os.path.splitext(video_name)[0]
        save_dir = os.path.join(output_dir, base_name)

        extract_frames(video_path, save_dir)


if __name__ == "__main__":
    process_all_videos(VIDEO_DIR, OUTPUT_DIR)