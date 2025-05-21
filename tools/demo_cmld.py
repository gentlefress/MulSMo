import logging
import os
import time
from builtins import ValueError
from multiprocessing.sharedctypes import Value
from pathlib import Path
import torch.nn.functional as F
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.data import ConcatDataset, DataLoader
# from torchsummary import summary
from tqdm import tqdm
from mld.config import parse_args
# from mld.datasets.get_dataset import get_datasets
from mld.data.get_data import get_datasets
from mld.data.sampling import subsample, upsample
from mld.models.get_model import get_model
from mld.utils.logger import create_logger
from moviepy.editor import VideoFileClip
from mld.models.architectures.mld_style_encoder_test import StyleClassification

t2m_kinematic_chain = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]

def build_dict_from_txt(filename):
    result_dict = {}
    
    with open(filename, 'r') as f:
        for line in f:
            parts = line.strip().split(" ")
            if len(parts) >= 3:
                key = parts[2]
                value = parts[1].split("_")[0]
                result_dict[key] = value
                
    return result_dict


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
    clip.write_gif(output_file, fps=20)  # fps 参数决定 GIF 的帧数，可以根据需要调整

def main():
    """
    get input text
    ToDo skip if user input text in command
    current tasks:
         1 text 2 mtion
         2 motion transfer
         3 random sampling
         4 reconstruction

    ToDo 
    1 use one funtion for all expoert
    2 fitting smpl and export fbx in this file
    3 
    """
    # parse options
    
    cfg = parse_args(phase="demo")
    cfg.FOLDER = cfg.TEST.FOLDER
    cfg.Name = "demo--" + cfg.NAME
    logger = create_logger(cfg, phase="demo")

    from mld.utils.demo_utils import load_example_input

    text, length = load_example_input(cfg.DEMO.EXAMPLE)
    task = "Example"

    
    # loading checkpoints
    logger.info("Loading checkpoints from {}".format(cfg.TEST.CHECKPOINTS))
    state_dict = torch.load(cfg.TEST.CHECKPOINTS,
                            map_location="cpu")["state_dict"]

    from collections import OrderedDict
    mld_state_dict = torch.load(cfg.TRAIN.PRETRAINED_MLD,
                            map_location="cpu")["state_dict"]
    
    vae_state_dict = torch.load(cfg.TRAIN.PRETRAINED_VAE,
                                map_location="cpu")["state_dict"]
    
    # extract encoder/decoder
    vae_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.split(".")[0] == "vae":
            name = k.replace("vae.", "")
            vae_dict[name] = v
    

    denoiser_dict = OrderedDict()
    for k, v in mld_state_dict.items():
        if k.split(".")[0] == "denoiser":
            name = k.replace("denoiser.", "")
            denoiser_dict[name] = v
    
    # load dataset to extract nfeats dim of model
    # cuda options
    if cfg.ACCELERATOR == "gpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
            str(x) for x in cfg.DEVICE)
        device = torch.device("cuda")
    dataset = get_datasets(cfg, logger=logger, phase="test")[0]
    model = get_model(cfg, dataset)
    base_dict = {}
    for k, v in state_dict.items():
        if k.startswith('style_function.'):
            continue
        else:
            base_dict[k] = v
    model.load_state_dict(base_dict, strict=False)

    style_dict = torch.load(cfg.TRAIN.PRETRAINED_STYLE)
    model.style_function.load_state_dict(style_dict, strict=True)
    
    
    style_dict = torch.load("../smoodi/src/experiments/style_encoder.pt")
    style_class = StyleClassification(nclasses=100)#.cuda()
    style_class.load_state_dict(style_dict, strict=True)
    
    dict_path = "/mnt/workspace/zheli/smoodi/src/100STYLE/100STYLE_name_dict.txt"
    # dict_path = "/work/vig/zhonglei/stylized_motion/dataset/HumanML3D/mocap_name_dict.txt"
    label_to_motion = build_dict_from_txt(dict_path)
    
    model.denoiser.load_state_dict(denoiser_dict, strict=False)
    # model.denoiser.mld_denoiser.load_state_dict(denoiser_dict, strict=True)
    # model.vae.load_state_dict(vae_state_dict, strict=False)

    logger.info("model {} loaded".format(cfg.model.model_type))
    model.sample_mean = cfg.TEST.MEAN
    model.fact = cfg.TEST.FACT
    model.to(device)
    model.eval()

    mld_time = time.time()

    # motion_path = "./test_data/proud_01_000_feat.npy"
    motion_path = "./test_data_100style/3"
    motion_list = os.listdir(motion_path)

    
    mean = torch.tensor(dataset.hparams.mean).cuda()
    std = torch.tensor(dataset.hparams.std).cuda()
    time_spent = 0
    avg_fps = 0
    avg_runpose = 0
    time_for100 = 0
    for motion_file in motion_list:
        full_name = motion_path + "/" + motion_file
        base_name = os.path.basename(full_name).split("_")[0]

        joints = np.load(full_name)
        
        m_length,_ = joints.shape
        if m_length < 196:
            joints = np.concatenate([joints,
                                     np.zeros((196 - m_length, joints.shape[1]))
                                     ], axis=0)
        
        joints = torch.from_numpy(joints).cuda().double()
        

        joints = joints.unsqueeze(0)


        output_dir = Path(os.path.join(cfg.FOLDER, str(cfg.model.model_type), str(cfg.NAME),"samples_" + cfg.TIME))
        output_dir.mkdir(parents=True, exist_ok=True)

        reference_motions = (joints - mean) / std
        # create mld model
        total_time = time.time()

        # ToDo
        # 1 choose task, input motion reference, text, lengths
        # 2 print task, input, output path
        #
        if not text:
            logger.info(f"Begin specific task{task}")
        
        # sample
        with torch.no_grad():
            rep_lst = []    
            rep_ref_lst = []
            texts_lst = []
            # task: input or Example
            if text:
                # prepare batch data
                # batch = {"length": length, "text": text,"motion":reference_motions, "style_text": "Balance"}
                batch = {"length": length, "text": text,"motion":reference_motions}

                for rep in range(cfg.DEMO.REPLICATION):
                    print("rep",rep)
                    # text motion transfer
                    joints = model(batch)
                    total_time = time.time() - total_time
                    feats = model(batch,feature="True")
                    predict_label = []
                    for data in feats:
                        logits = style_class(data.unsqueeze(0))
                        probabilities = F.softmax(logits, dim=1)

                        predicted = torch.argmax(probabilities).item()
                        motion_name = label_to_motion[str(predicted)]
                        predict_label.append(motion_name)
                    # cal inference time
                    infer_time = time.time() - mld_time
                    num_batch = 1
                    num_all_frame = sum(batch["length"])
                    num_ave_frame = sum(batch["length"]) / len(batch["length"])

                    # upscaling to compare with other methods
                    # joints = upsample(joints, cfg.DATASET.KIT.FRAME_RATE, cfg.DEMO.FRAME_RATE)
                    from mld.data.humanml.utils.plot_script import plot_3d_motion

                    nsample = len(joints)
                    id = 0

                    print("nsample",nsample)
                    for i in range(nsample):
                        npypath = str(output_dir /
                                    f"{base_name}_{length[i]}_batch{id}_{rep}.npy")
                        # with open(npypath.replace(".npy", ".txt"), "w") as text_file:
                        #     text_file.write(batch["text"][i])
                        np.save(npypath, joints[i].detach().cpu().numpy())
                        logger.info(f"Motions are generated here:\n{npypath}")

                        fig_path = Path(str(npypath).replace(".npy",".mp4"))
                        gif_path = Path(str(npypath).replace(".npy",".gif"))
                        real_label = npypath.split('/')[-1].split('_')[0]
                        plot_3d_motion(fig_path,t2m_kinematic_chain, joints[i].detach().cpu().numpy(), title=batch["text"][i] + " " + predict_label[i],dataset='humanml',fps=20)
                        # plot_3d_motion(fig_path,t2m_kinematic_chain, joints[i].detach().cpu().numpy(), title=predict_label[i],dataset='humanml',fps=20)
                        convert_mp4_to_gif(str(fig_path),str(gif_path))
                    
                    if cfg.DEMO.OUTALL:
                        rep_lst.append(joints)
                        texts_lst.append(batch["text"])
                        
                        
                if cfg.DEMO.OUTALL:
                    grouped_lst = []
                    for n in range(nsample):
                        grouped_lst.append(torch.cat([r[n][None] for r in rep_lst], dim=0)[None]) 
                    combinedOut = torch.cat(grouped_lst, dim=0)
                    try:
                        # save all motions
                        npypath = str(output_dir / f"{task}_{length[i]}_all.npy")
                        
                        np.save(npypath,combinedOut.detach().cpu().numpy())
                        with open(npypath.replace('npy','txt'),"w") as text_file: 
                            for texts in texts_lst:
                                for text in texts:
                                    text_file.write(text)
                                    text_file.write('\n')
                        logger.info(f"All reconstructed motions are generated here:\n{npypath}")
                    except:
                        raise ValueError("Lengths of motions are different, so we cannot save all motions in one file.")
                    

        # random samlping
        

        # ToDo fix time counting
        print(f'MLD Infer time - This/Ave batch: {infer_time/num_batch:.2f}')
        print(f'MLD Infer FPS - Total batch: {num_all_frame/infer_time:.2f}')
        print(f'MLD Infer time - This/Ave batch: {infer_time/num_batch:.2f}')
        print(f'MLD Infer FPS - Total batch: {num_all_frame/infer_time:.2f}')
        print(
            f'MLD Infer FPS - Running Poses Per Second: {num_ave_frame*infer_time/num_batch:.2f}')
        print(
            f'MLD Infer FPS - {num_all_frame/infer_time:.2f}s')
        print(
            f'MLD Infer FPS - Running Poses Per Second: {num_ave_frame*infer_time/num_batch:.2f}')

        # todo no num_batch!!!
        # num_batch=> num_forward
        print(
            f'MLD Infer FPS - time for 100 Poses: {infer_time/(num_batch*num_ave_frame)*100:.2f}'
        )
        print(
            f'Total time spent: {total_time:.2f} seconds (including model loading time and exporting time).'
        )
        time_spent += total_time
        avg_fps += num_all_frame/infer_time
        avg_runpose += num_ave_frame*infer_time/num_batch
        time_for100 += infer_time/(num_batch*num_ave_frame)*100
    # print(
    #     f'Average time spent: {time_spent/i:.2f} seconds.'
    # )     
    # print(f'Avg MLD Infer FPS - Total batch: {avg_fps/i:.2f}')    
    # print(
    #     f'Avg Run Pose- Running Poses Per Second: {avg_runpose/i:.2f}')  
    # print(
    #     f'Avg MLD Infer FPS - time for 100 Poses: {time_for100/i:.2f}')                    
    if cfg.DEMO.RENDER:
        # plot with lines
        from mld.data.humanml.utils.plot_script import plot_3d_motion
        fig_path = Path(str(npypath).replace(".npy",".mp4"))
        plot_3d_motion(fig_path, joints, title=text, fps=cfg.DEMO.FRAME_RATE)

        logger.info(f"Motions are rendered here:\n{os.path.dirname(npypath)}")


if __name__ == "__main__":
    main()