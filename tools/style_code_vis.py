import os
from pprint import pformat

import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint
# from pytorch_lightning.strategies.ddp import DDPStrategy
from statistics import mean
from torch.optim import AdamW

from mld.callback import ProgressLogger
from mld.config import parse_args
from mld.data.get_data import get_datasets
from mld.models.get_model import get_model
from mld.utils.logger import create_logger
from mld.data.humanml.data.dataset import StyleCodeVis


import numpy as np
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

def reset_loss_dict(loss_dict):
    loss_dict = {
        "crossentropy_loss": []
    }

def main():
    # create dataset
    test_dataset = StyleCodeVis('test')
    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=1, shuffle=True)

    cfg = parse_args(phase="demo")
    cfg.FOLDER = cfg.TEST.FOLDER
    cfg.Name = "demo--" + cfg.NAME
    logger = create_logger(cfg, phase="demo")

    from mld.utils.demo_utils import load_example_input

    
    # loading checkpoints
    logger.info("Loading checkpoints from {}".format(cfg.TEST.CHECKPOINTS))
    state_dict = torch.load(cfg.TEST.CHECKPOINTS,
                            map_location="cpu")["state_dict"]

    from collections import OrderedDict
    mld_state_dict = torch.load(cfg.TRAIN.PRETRAINED_MLD,
                            map_location="cpu")["state_dict"]
    
    vae_state_dict = torch.load(cfg.TRAIN.PRETRAINED_VAE,
                                map_location="cpu")["state_dict"]
    
    style_dict = torch.load(cfg.TRAIN.PRETRAINED_STYLE)
    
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
    model.load_state_dict(state_dict, strict=False)
    # model.style_function.load_state_dict(style_dict, strict=True)

    logger.info("model {} loaded".format(cfg.model.model_type))
    model.sample_mean = cfg.TEST.MEAN
    model.fact = cfg.TEST.FACT
    model.to(device)
    model.eval()

    model = model.cuda()
   
    all_style_codes = []
    all_labels = []

    for i, test_data in enumerate(testloader):
        text = test_data[0]

        length = test_data[2]
        reference_motions = test_data[4].cuda()
        label = test_data[6]

        batch = {"length": length, "text": text,"motion":reference_motions}
        if int(label[0]) >= 10:
            continue
        
        style_code = model.predicted_style_noise(batch)[0]

        # style_code = model.denoiser.style_encoder(reference_motions,stage="Encode") 
        # style_code = model.denoiser.style_proj(style_code)     

        # generated_motion = model(batch,feature="True")
        # generated_motion = generated_motion.cuda()
        # style_code = model.style_function(generated_motion,stage="Encode")         

        all_style_codes.append(style_code.detach().cpu().numpy())
        all_labels.append(label)

   
    all_style_codes = np.concatenate(all_style_codes, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    tsne = TSNE(n_components=2, random_state=0)
    style_codes_2d = tsne.fit_transform(all_style_codes)

    # 可视化
    plt.figure(figsize=(10, 8))
    for label in np.unique(all_labels):
        indices = all_labels == label
        plt.scatter(style_codes_2d[indices, 0], style_codes_2d[indices, 1], label=label.zfill(2))
    plt.legend()
    plt.title("t-SNE Visualization of Predicted Noise")
    plt.xlabel("t-SNE Feature 1")
    plt.ylabel("t-SNE Feature 2")
    
    plt.savefig('tsne_visualization.png', dpi=300)  # 指定文件名和分辨率
    plt.close()

if __name__ == "__main__":
    main()
