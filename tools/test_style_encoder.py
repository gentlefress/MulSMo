import os
from pprint import pformat
import torch.nn.functional as F

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint
# from pytorch_lightning.strategies.ddp import DDPStrategy
from statistics import mean
from torch.optim import AdamW
import numpy as np
from mld.callback import ProgressLogger
from mld.config import parse_args
from mld.data.get_data import get_datasets
from mld.models.get_model import get_model
from mld.utils.logger import create_logger
from mld.models.architectures.mld_style_encoder import StyleClassification
from mld.data.humanml.data.dataset import StyleMotionDataset

def reset_loss_dict(loss_dict):
    loss_dict = {
        "crossentropy_loss": []
    }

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

def main():
    style_dict = torch.load("./experiments/style_classifier.pt")
    model = StyleClassification(nclasses=47).cuda()
    model.load_state_dict(style_dict, strict=True)
    
    dict_path = "/work/vig/zhonglei/stylized_motion/dataset_all/100STYLE_name_dict_Filter.txt"
    # dict_path = "/work/vig/zhonglei/stylized_motion/dataset/HumanML3D/mocap_name_dict.txt"
    label_to_motion = build_dict_from_txt(dict_path)

    motion_path = "./test_data_100style"
    motion_list = os.listdir(motion_path)

    mean = torch.from_numpy(np.load('/work/vig/zhonglei/stylized_motion/dataset_all/Mean.npy')).cuda()
    std = torch.from_numpy(np.load('/work/vig/zhonglei/stylized_motion/dataset_all/Std.npy')).cuda()
    # mean = torch.from_numpy(np.load('/work/vig/zhonglei/stylized_motion/dataset/mocap/Mean.npy')).cuda()
    # std = torch.from_numpy(np.load('/work/vig/zhonglei/stylized_motion/dataset/mocap/Std.npy')).cuda()
    for motion_file in motion_list:
        full_name = motion_path + "/" + motion_file
        # base_name = os.path.basename(full_name).split("_")[0]

        joints = np.load(full_name)
        joints = torch.from_numpy(joints).cuda().double()
        joints = joints.unsqueeze(0)

        joints = (joints - mean) / std
        
        joints = joints[:,:196,:]
        # print("joints",joints.shape)
        logits = model(joints)
        probabilities = F.softmax(logits, dim=1)
        predicted = torch.argmax(probabilities).item()
        motion_name = label_to_motion[str(predicted)]
        # print("name:%s -> %s" % (base_name,motion_name))
        print("name:%s -> %s" % (full_name,motion_name))
    

if __name__ == "__main__":
    main()
