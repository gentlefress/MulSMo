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
import torch.nn as nn
from mld.callback import ProgressLogger
from mld.config import parse_args
from mld.data.get_data import get_datasets
from mld.models.get_model import get_model
from mld.utils.logger import create_logger
from mld.models.architectures.mld_style_encoder import StyleClassification
from mld.data.humanml.data.dataset import StyleMotionDataset,StyleMotionDatasetTri
from mld.models.get_model import get_model
from collections import OrderedDict

def reset_loss_dict(loss_dict):
    loss_dict = {
        "crossentropy_loss": []
    }


class CenterLoss(nn.Module):
    """Center loss.

    Reference:
    Wen et al. A Discriminative Feature Learning Approach for Deep Face Recognition. ECCV 2016.

    Args:
        num_classes (int): number of classes.
        feat_dim (int): feature dimension.
    """

    def __init__(self, num_classes=10, feat_dim=2, use_gpu=True):
        super(CenterLoss, self).__init__()
        self.num_classes = num_classes
        self.feat_dim = feat_dim
        self.use_gpu = use_gpu

        if self.use_gpu:
            self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim).cuda())
        else:
            self.centers = nn.Parameter(torch.randn(self.num_classes, self.feat_dim))

    def forward(self, x, labels):
        """
        Args:
            x: feature matrix with shape (batch_size, feat_dim).
            labels: ground truth labels with shape (batch_size).
        """
        batch_size = x.size(0)
        distmat = torch.pow(x, 2).sum(dim=1, keepdim=True).expand(batch_size, self.num_classes) + \
                  torch.pow(self.centers, 2).sum(dim=1, keepdim=True).expand(self.num_classes, batch_size).t()
        distmat.addmm_(1, -2, x, self.centers.t())

        classes = torch.arange(self.num_classes).long()
        if self.use_gpu: classes = classes.cuda()
        labels = labels.unsqueeze(1).expand(batch_size, self.num_classes)
        mask = labels.eq(classes.expand(batch_size, self.num_classes))

        dist = distmat * mask.float()
        loss = dist.clamp(min=1e-12, max=1e+12).sum() / batch_size

        return loss

def main():

    cfg = parse_args(phase="demo")
    cfg.FOLDER = cfg.TEST.FOLDER
    cfg.Name = "demo--" + cfg.NAME
    logger = create_logger(cfg, phase="demo")

    logger.info("Loading checkpoints from {}".format(cfg.TEST.CHECKPOINTS))
    state_dict = torch.load(cfg.TEST.CHECKPOINTS,
                            map_location="cpu")["state_dict"]

    
    
    vae_state_dict = torch.load(cfg.TRAIN.PRETRAINED_VAE,
                                map_location="cpu")["state_dict"]

    vae_dict = OrderedDict()
    for k, v in vae_state_dict.items():
        if k.split(".")[0] == "vae":
            name = k.replace("vae.", "")
            vae_dict[name] = v
    
    dataset = get_datasets(cfg, logger=logger, phase="test")[0]
    # mld = get_model(cfg, dataset)
    # mld.load_state_dict(state_dict, strict=False)
    # mld.vae.load_state_dict(vae_dict, strict=True)
    # mld = mld.cuda()
    # create dataset
    # datasets = StyleMotionDataset('train')
    test_dataset = StyleMotionDataset('test')

    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=16, shuffle=True)
 
  
    style_dict = torch.load("./experiments/mld/style_classification/style_encoder_robust47200.pt")
    model = StyleClassification(nclasses=47).cuda()
    model.load_state_dict(style_dict, strict=True)
    
    # model.eval()
    total = 0
    correct = 0


    # for i, test_data in enumerate(testloader):
    #     # input_motions = mld.reconstruct(test_data, feature='True')
    #     # input_motions = mld(test_data, feature='True')
    #     # input_motions = test_data["motion"]
    #     output_score = model(input_motions.cuda())
    #     _, predicted = torch.max(output_score, 1)
    #     total += test_data["motion"].size(0)
    #     correct += (predicted == test_data["label"]).sum().item()

    print('Test: | accuracy: {:.4f}%'.format(100*(correct / total)))

   


if __name__ == "__main__":
    main()
