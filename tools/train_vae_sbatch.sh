#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=196:00:00
#SBATCH --job-name=train_vae
#SBATCH --mem=80G
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a5000:1
#SBATCH --mail-user=zhongleilz@icloud.com
#SBATCH --mail-type=FAIL,END 

bash /work/vig/zhonglei/stylized_motion/motion-latent-diffusion/train_vae.sh