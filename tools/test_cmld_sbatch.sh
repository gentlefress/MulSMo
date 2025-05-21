#!/bin/bash
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --job-name=TEST_CMLD_100STYLE_W_STYLETEXT_CYCLE100_100TIME

#SBATCH --mem=32G
#SBATCH --partition=jiang
#SBATCH --gres=gpu:a5000:1
#SBATCH --mail-user=zhongleilz@icloud.com
#SBATCH --mail-type=FAIL,END 

bash /work/vig/zhonglei/stylized_motion/motion-latent-diffusion/test.sh