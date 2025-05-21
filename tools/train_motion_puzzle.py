import os
# from pprint import pformat

# import pytorch_lightning as pl
import torch
# from omegaconf import OmegaConf
# from pytorch_lightning import loggers as pl_loggers
# from pytorch_lightning.callbacks import ModelCheckpoint
# from pytorch_lightning.strategies.ddp import DDPStrategy
from statistics import mean
from torch.optim import AdamW
import yaml

# from mld.callback import ProgressLogger
# from mld.utils.logger import create_logger
# from mld.models.architectures.mld_style_encoder import StyleClassification,FocalLoss,ArcMarginProduct
from mld.data.humanml.data.dataset import MotionDatasetPuzzle
from motion_puzzle.model_1d import Generator
from motion_puzzle.radam import RAdam

import torch.nn.functional as F

def get_config(config):
    with open(config, 'r') as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)
    
def reset_loss_dict(loss_dict):
    loss_dict = {
        "crossentropy_loss": []
    }

def save_checkpoint(model, epoch):
    model_dir = "./experiments/motion_puzzle_1d"
    gen_path = os.path.join(model_dir, 'gen_mocap_%03d.pt' % epoch)

    # DataParallel wrappers keep raw model object in .module attribute
    raw_gen = model.module if hasattr(model, "module") else model
    # raw_gen_ema = self.gen_ema.module if hasattr(self.gen_ema, "module") else self.gen_ema

    torch.save(raw_gen.state_dict(), gen_path)
    print('Saved model at epoch %d' % epoch)

def compute_gen_loss(model, xa, xb,config):
    xaa, xbb, xab, xaba, xabb = model(xa, xb)
    
    loss_recon = F.l1_loss(xaa, xa) + F.l1_loss(xbb, xb)
    loss_cyc_con = F.l1_loss(xaba, xa)
    loss_cyc_sty = F.l1_loss(xabb, xb)
    loss_sm_rec = F.l1_loss((xaa[..., :-1] - xaa[..., 1:]), (xa[..., :-1] - xa[..., 1:])) + \
                       F.l1_loss((xbb[..., :-1] - xbb[..., 1:]), (xb[..., :-1] - xb[..., 1:]))
    loss_sm_cyc = F.l1_loss((xaba[..., :-1] - xaba[..., 1:]), (xa[..., :-1] - xa[..., 1:])) + \
                       F.l1_loss((xabb[..., :-1] - xabb[..., 1:]), (xb[..., :-1] - xb[..., 1:]))

        # summary
    l_total = (config['rec_w'] * loss_recon
                 + config['cyc_con_w'] * loss_cyc_con
                 + config['cyc_sty_w'] * loss_cyc_sty
                 + config['sm_rec_w'] * loss_sm_rec
                 + config['sm_cyc_w'] * loss_sm_cyc)
            
    l_dict = {'loss_total': l_total,
                  'loss_recon': loss_recon,
                  'loss_cyc_con': loss_cyc_con,
                  'loss_cyc_sty': loss_cyc_sty,
                  'loss_sm_rec': loss_sm_rec,
                  'loss_sm_cyc': loss_sm_cyc}

    return l_total, l_dict


def main():
    # create dataset
    datasets = MotionDatasetPuzzle('train')
    test_dataset = MotionDatasetPuzzle('test')
    config = get_config("./motion_puzzle/configs/config.yaml")

    dataloader = torch.utils.data.DataLoader(dataset=datasets, batch_size=24, shuffle=True,drop_last=True)
    testloader = torch.utils.data.DataLoader(dataset=test_dataset, batch_size=16, shuffle=True)

    model = Generator().cuda()
    lr_gen = config['lr_gen']
    gen_params = list(model.parameters())
    optimizer = RAdam([p for p in gen_params if p.requires_grad],
                              lr=lr_gen, weight_decay=config['weight_decay'])#AdamW(params=filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    loss_dict = {
        "crossentropy_loss": [],
        "tri_loss":[]
    }

    log_freq = 2
    n_epoch = 50

    test_freq = 10
    save_freq = 10
    model_dir = "/work/vig/zhonglei/stylized_motion/motion-latent-diffusion/experiments"
    model.train()
    
    for epoch in range(n_epoch):
        for i, train_data in enumerate(dataloader):
            sty_data = train_data["motion_1"].float()
            con_data = train_data["motion_2"].float()

            # sty_data = sty_data.permute(0,3,2,1).contiguous()
            # con_data = con_data.permute(0,3,2,1).contiguous()

            sty_data = sty_data.permute(0,2,1).contiguous()
            con_data = con_data.permute(0,2,1).contiguous()

            gen_loss_total, gen_loss_dict = compute_gen_loss(model,con_data, sty_data,config)
            
            optimizer.zero_grad()
            gen_loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            log = "Epoch [%i/%i], " % (epoch+1, n_epoch)
            all_losses = dict()
            for loss in [gen_loss_dict]:
                for key, value in loss.items():
                    all_losses[key] = value
            log += ' '.join(['%s: [%.2f]' % (key, value) for key, value in all_losses.items()])
            print(log)

        if (epoch+1) % save_freq == 0:
            save_checkpoint(model,epoch+1)
   


if __name__ == "__main__":
    main()
