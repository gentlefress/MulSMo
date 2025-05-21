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
from mld.models.architectures.mld_style_encoder_text import StyleClassification,FocalLoss,ArcMarginProduct
from mld.data.humanml.data.dataset import StyleMotionDataset,StyleMotionDatasetTri
import torch.nn.functional as F
import numpy as np
def reset_loss_dict(loss_dict):
    loss_dict = {
        "crossentropy_loss": []
    }
def build_dict_from_txt_label(filename):
    result_dict = {}
    
    with open(filename, 'r') as f:
        for line in f:
            parts = line.strip().split(" ")
            if len(parts) >= 3:
                key = parts[2]
                value = parts[1].split("_")[0]
                result_dict[key] = value
                
    return result_dict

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
    datasets = StyleMotionDataset('train')
    test_dataset = StyleMotionDataset('test')

    dataloader = torch.utils.data.DataLoader(dataset=datasets, batch_size=128, shuffle=True,drop_last=True)
    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=16, shuffle=True)
    criterion = torch.nn.CrossEntropyLoss()
    center_loss = CenterLoss(47,256)
    style_label = "../smoodi/src/100STYLE/100STYLE_name_filter_dict.txt"
    label_to_motion = build_dict_from_txt_label(style_label)    
    # tri_criterion = torch.nn.TripletMarginLoss(margin=1.0, p=2, eps=1e-7)
    # criterion = FocalLoss(gamma=2)

    # metric_fc = ArcMarginProduct(256, 41, s=100, m=0.5, easy_margin=False).cuda()
    # create model
    # model = StyleEncoder().cuda()
    # style_dict = torch.load("./experiments/style_encoder_test500.pt")
    model = StyleClassification(nclasses=47).cuda()
    # style_dict = torch.load("./experiments/mld/style_classification/style_encoder_robust47200.pt")
    # model.load_state_dict(style_dict, strict=True)   
    # image_feat = model.encode_image()    
    # outputscore = model.classifier(image_feat)
    # predicted = torch.max(outputscore, 1)[1]
    # model.load_state_dict(style_dict, strict=True)
    # temp = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
    optimizer = AdamW(params=filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    loss_dict = {
        "crossentropy_loss": [],
        # "contrastive_loss": [],
        # "tri_loss":[]
    }


    log_freq = 2
    n_epoch = 200

    test_freq = 10
    save_freq = 100
    model_dir = "./experiments/mld/style_classification_temporal"
    # model_dir = "./experiments/mld/style_classification_oneword"
    model.train()
    
    for epoch in range(n_epoch):
        total = 0
        correct = 0
        for i, train_data in enumerate(dataloader):
            optimizer.zero_grad()


            motion_input = train_data['motion']
            texts = train_data["text"]
            output_score, feat = model(motion_input,texts,stage="Both")
            # output_score,feat,text_feat = model(motion_input,texts,stage="Both")
            _, predicted = torch.max(output_score, 1)
            total += train_data["motion"].size(0)
            correct += (predicted == train_data["label"]).sum().item()

            
            loss = criterion(output_score,train_data['label']) +0.001*center_loss(feat,train_data['label'])
            # lat = F.normalize(feat, dim=-1, p=2)
            # text_feat = F.normalize(text_feat, dim=-1, p=2)
            # logits_per_mo_text = temp * lat @ text_feat.t()
            # logits_per_text_mo = temp * text_feat @ lat.t()
            # bs = lat.size(0)
            # targets = torch.linspace(0, bs - 1, bs, dtype=int).to(
            #     lat.device
            # )
            # loss_text = (F.cross_entropy(logits_per_mo_text, targets, label_smoothing=0.1) + \
            #         F.cross_entropy(logits_per_text_mo, targets, label_smoothing=0.1)) / 2                
            # loss_all = loss + loss_text
            loss_dict["crossentropy_loss"].append(loss.item())
            # loss_dict["contrastive_loss"].append(loss_text.item())
            # loss_dict["tri_loss"].append(trip_loss.item())

            # loss_all.backward()
            loss.backward()
            optimizer.step()

            if (i + 1) % log_freq == 0:
                print('Train: Epoch [{}/{}], Step [{}/{}]| loss_classification: {:.4f} accuracy: {:.4f}'.format(epoch + 1, n_epoch, i + 1, len(dataloader), mean(loss_dict["crossentropy_loss"]), 100*(correct / total)))
                # print('Train: Epoch [{}/{}], Step [{}/{}]| loss_classification: {:.4f}  loss_contrastive: {:.4f} accuracy: {:.4f}'.format(epoch + 1, n_epoch, i + 1, len(dataloader), mean(loss_dict["crossentropy_loss"]), mean(loss_dict["contrastive_loss"]), 100*(correct / total)))

        if (epoch + 1) % test_freq == 0:
            model.eval()
            total = 0
            correct = 0
            for i, test_data in enumerate(testloader):
                output_score = model(test_data['motion'], test_data["text"])
                _, predicted = torch.max(output_score, 1)
                total += test_data["motion"].size(0)
                correct += (predicted == test_data["label"]).sum().item()

            print('Test: Epoch [{}/{}]| accuracy: {:.4f}%'
                                 .format(epoch + 1, n_epoch, 100*(correct / total)))
            model.train()

        if (epoch+1) % save_freq == 0:
            torch.save(model.state_dict(), os.path.join(model_dir, "style_encoder_robust47{}.pt".format(epoch+1)))

   


if __name__ == "__main__":
    main()
