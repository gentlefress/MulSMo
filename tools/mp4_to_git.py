
from moviepy.editor import VideoFileClip
import os

def convert_mp4_to_gif(input_file, output_file, resize=None):
    """
    Convert an MP4 video to GIF.

    Parameters:
    - input_file: Path to the input MP4 video.
    - output_file: Path to the output GIF file.
    - start_time: Optional. Starting time of the clip (in seconds or (min, sec) format).
    - end_time: Optional. Ending time of the clip (in seconds or (min, sec) format).
    - resize: Optional. New size for the gif, either in format (width, height) or as a single number (scale factor).
    """
    clip = VideoFileClip(input_file)

    # if resize:
    #     clip = clip.resize(resize)
    clip.write_gif(output_file, fps=30)



def list_mp4_files(directory):
    """
    遍历指定目录中的所有MP4文件

    参数:
    directory (str): 要遍历的目录路径

    返回:
    list: 目录中所有MP4文件的路径列表
    """
    mp4_files = []  # 用于存储找到的MP4文件的路径
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith(".mp4"):
                mp4_files.append(os.path.join(root, file))
    return mp4_files 



directory = './test_data_render'
target_directory = './test_data_render_gif'

mp4_list = list_mp4_files(directory)

for item in mp4_list:
    print("item",item)
    target_path = item.replace(directory,target_directory)

    print("target_path",target_path)
    target_path = target_path.replace('.mp4','.gif')
    convert_mp4_to_gif(item,target_path)
    print("target_path",target_path)