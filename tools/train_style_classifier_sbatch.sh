#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --job-name=train_style_classification
#SBATCH --mem=64
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a5000:1
#SBATCH --mail-user=zhongleilz@icloud.com
#SBATCH --mail-type=FAIL,END 

bash /work/vig/zhonglei/stylized_motion/motion-latent-diffusion/train_style_classifier.sh