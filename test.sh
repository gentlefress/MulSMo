module load cuda/11.8
module load gcc/11.1.0
module load ffmpeg/20190305
python -m test_cmld --cfg configs/config_cmld_humanml3d.yaml --cfg_assets configs/assets.yaml
# python -m test --cfg configs/config_cmld_humanml3d.yaml --cfg_assets configs/assets.yaml
# python -m test_style_encoder --cfg configs/config_cmld_humanml3d.yaml --cfg_assets configs/assets.yaml