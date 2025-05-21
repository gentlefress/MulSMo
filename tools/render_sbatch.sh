#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=96:00:00
#SBATCH --job-name=render
#SBATCH --mem=32
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a5000:1
#SBATCH --mail-user=zhongleilz@icloud.com
#SBATCH --mail-type=FAIL,END 

bash /work/vig/zhonglei/stylized_motion/motion-latent-diffusion/render.sh