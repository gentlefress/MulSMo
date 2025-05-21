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
from mld.models.architectures.mld_style_encoder import StyleClassification,FocalLoss,ArcMarginProduct
from mld.data.humanml.data.dataset import ContentMotionDataset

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
    # create dataset
    datasets = ContentMotionDataset('train')
    test_dataset = ContentMotionDataset('test')

    dataloader = torch.utils.data.DataLoader(dataset=datasets, batch_size=128, shuffle=True,drop_last=True)
    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=16, shuffle=True)
    criterion = torch.nn.CrossEntropyLoss()
    # center_loss = CenterLoss(47,256)
    # tri_criterion = torch.nn.TripletMarginLoss(margin=1.0, p=2, eps=1e-7)
    # criterion = FocalLoss(gamma=2)

    # metric_fc = ArcMarginProduct(256, 41, s=100, m=0.5, easy_margin=False).cuda()
    # create model
    # model = StyleEncoder().cuda()
    # style_dict = torch.load("./experiments/style_encoder_test500.pt")
    model = StyleClassification(nclasses=6).cuda()
    # model.load_state_dict(style_dict, strict=True)

    optimizer = AdamW(params=filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    loss_dict = {
        "crossentropy_loss": [],
    }


    log_freq = 2
    n_epoch = 200

    test_freq = 10
    save_freq = 100
    model_dir = "/work/vig/zhonglei/stylized_motion/motion-latent-diffusion/experiments"
    model.train()
    
    for epoch in range(n_epoch):
        total = 0
        correct = 0
        for i, train_data in enumerate(dataloader):
            optimizer.zero_grad()


            motion_input = train_data['motion']

            output_score,feat = model(motion_input,stage="Both")

            _, predicted = torch.max(output_score, 1)
            total += train_data["motion"].size(0)
            correct += (predicted == train_data["label"]).sum().item()

            
            loss = criterion(output_score,train_data['label']) #+0.001*center_loss(feat,train_data['label'])
            loss_all = loss
            loss_dict["crossentropy_loss"].append(loss.item())
            # loss_dict["tri_loss"].append(trip_loss.item())

            loss_all.backward()
            optimizer.step()

            if (i + 1) % log_freq == 0:
                print('Train: Epoch [{}/{}], Step [{}/{}]| loss: {:.4f}  accuracy: {:.4f}'.format(epoch + 1, n_epoch, i + 1, len(dataloader), mean(loss_dict["crossentropy_loss"]),100*(correct / total)))

        if (epoch + 1) % test_freq == 0:
            model.eval()
            total = 0
            correct = 0
            for i, test_data in enumerate(testloader):
                output_score = model(test_data['motion'])
                _, predicted = torch.max(output_score, 1)
                total += test_data["motion"].size(0)
                correct += (predicted == test_data["label"]).sum().item()

            print('Test: Epoch [{}/{}]| accuracy: {:.4f}%'
                                 .format(epoch + 1, n_epoch, 100*(correct / total)))
            model.train()

        if (epoch+1) % save_freq == 0:
            torch.save(model.state_dict(), os.path.join(model_dir, "content_encoder_xia_{}.pt".format(epoch+1)))

   


if __name__ == "__main__":
    main()
