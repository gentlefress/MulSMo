#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=128:00:00
#SBATCH --job-name=train_CMLD_100STYLE_W_STYLETEXT_CYCLE100_V1_01_Train_Both
#SBATCH --mem=64G
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a5000:1
#SBATCH --mail-user=zhongleilz@icloud.com
#SBATCH --mail-type=FAIL,END 

bash /work/vig/zhonglei/stylized_motion/motion-latent-diffusion/train_cmld.sh