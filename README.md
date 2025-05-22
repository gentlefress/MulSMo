# MulSMo: Multimodal Stylized Motion Generation by Bidirectional Control Flow
### train MulSMo
```
python train.py --cfg configs/config_cmld_humanml3d.yaml --cfg_assets configs/assets.yaml --batch_size 40 --nodebug
```
### test MulSMo
```
python test_cmld.py --cfg configs/config_cmld_humanml3d.yaml --cfg_assets configs/assets.yaml
```
### train style classifier
```
python train_style_classification.py
```
### train style adaptor
```
python train_style_adaptor.py
```
## Pretrained Weights
### Vanilla MLD weights
https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/mld.ckpt
### Style Classifier Weights
filtered 47 styles: https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/style_classifier.ckpt

100 styles: https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/style_encoder.ckpt
### MulSMo-MLD weights
https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/mulsmo.ckpt



