from moviepy.editor import VideoFileClip
import os

import imageio

def extract_frames(video_path, output_dir):
    """
    Extracts frames from a video file and saves them as PNG images in a specified output directory.

    Parameters:
    - video_path: Path to the input video file.
    - output_dir: Directory where the output images will be saved.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    video = VideoFileClip(video_path)
    for i, frame in enumerate(video.iter_frames()):
        frame_path = os.path.join(output_dir, f"frame_{i+1:04d}.png")
        imageio.imwrite(frame_path, frame)  # Save the frame as a PNG image

if __name__ == "__main__":
    video_path = "./test_data_sketch/Superman.mp4"  # Replace with your video file path
    output_dir = "./test_data_sketch/frames"  # Replace with your desired output directory
    extract_frames(video_path, output_dir)


# python run_object_sketching.py --target_file ./target_images/frame_0004.png
