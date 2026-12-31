# MulSMo

**Multimodal Stylized Motion Generation by Bidirectional Control Flow**

[Paper](https://arxiv.org/abs/2412.09901) · [PDF](https://arxiv.org/pdf/2412.09901) · [Training](#training) · [Checkpoints](#checkpoints) · [Tests](#offline-tests)

MulSMo generates motion from a content prompt and a reference style. A second Transformer stream exchanges features with a frozen motion generator through zero-initialized projections. A separately trained adaptor maps CLIP style descriptions into the motion style space.

This repository provides the **MulSMo-MLD training variant**. The main experiments in the paper use MaTLD with LaMP. The released MLD backbone, style encoder and training recipe here do not establish reproduction of those results.

## Setup

Run the commands from the repository root. Use a fresh Python environment with a PyTorch build suitable for your hardware. The CPU tests use PyTorch 2.6.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py --help
```

For CUDA, install the matching [PyTorch build](https://pytorch.org/get-started/locally/) before installing the remaining requirements. The trainer selects CUDA when available. Use `--device cpu` for local checks.

### Checkpoints

| File | Purpose |
| --- | --- |
| [mld.ckpt](https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/mld.ckpt) | VAE and vanilla content denoiser |
| [style_encoder.pt](https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/style_encoder.pt) | 100-class encoder for MulSMo and the adaptor |
| [style_classifier.pt](https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/style_classifier.pt) | Optional 47-class classifier for the filtered split |
| [mulsmo.ckpt](https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo/mulsmo.ckpt) | Historical Lightning experiment with additional style decoder and middle layers |

Download the training weights and optional classifier. Check their SHA-256 hashes before use.

```bash
mkdir -p checkpoints
base=https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/mulsmo
for file in mld.ckpt style_encoder.pt style_classifier.pt; do
  curl -fL --retry 3 "$base/$file" -o "checkpoints/$file" || exit 1
done
shasum -a 256 -c prepare/weights.sha256
```

The historical `mulsmo.ckpt` has a different architecture. Keep it separate from the initialization and resume files below. The trainer checks backbone keys and uses tensor-only PyTorch loading. The legacy demo and evaluation scripts have separate dependencies and are outside the tested training workflow.

The first diffusion run loads `openai/clip-vit-large-patch14` (768 dimensions). The adaptor uses `openai/clip-vit-base-patch32` (512 dimensions). Set `--clip` to a local Hugging Face model directory containing the projected text encoder and tokenizer for offline training.

## Data

Use preprocessed HumanML3D and 100STYLE features with the same joint order and normalization convention. Obtain the datasets and their splits separately. Raw BVH files need conversion before training. The training code reads the following layout.

```text
datasets/
├── HumanML3D/
│   ├── Mean.npy              # 263 values
│   ├── Std.npy               # 263 positive values
│   ├── train.txt             # one motion ID per line
│   ├── new_joint_vecs/<id>.npy
│   └── texts/<id>.txt
└── 100STYLE/
    ├── new_joint_vecs/<id>.npy
    ├── text/<id>.txt         # content captions for diffusion
    ├── train_100STYLE_Full.txt
    ├── 100STYLE_name_dict.txt
    ├── train_100STYLE_Filter.txt
    ├── 100STYLE_name_filter_dict.txt
    ├── test_100STYLE_Filter.txt
    └── test_100STYLE_Full.txt
```

- Each motion is an unnormalized float array of shape `[frames, 263]`. Both datasets use HumanML3D statistics. Clips shorter than 40 frames are skipped. Training crops to a multiple of four frames up to 196 and masks batch padding.
- Each caption occupies one line. Plain text and `caption#tokens#start#end` are accepted. Timestamps are in seconds at 20 fps. Zero start and end select the full motion.
- Each style dictionary row begins with `id style_motion_name integer_label`, for example `000123 Angry_walk 0`. Use zero-based labels. The adaptor takes the style word before the first underscore.
- Diffusion uses the full 100STYLE split and captions. Classifier and adaptor training use the corresponding label dictionary. Test splits are only read with `--validate`. All stages require HumanML3D statistics.

Change paths in [configs/assets.yaml](configs/assets.yaml) or pass `--human-root` and `--style-root`. CLI arguments override YAML defaults. The active training options are defined in [cli.py](mld/training/cli.py). Legacy evaluation, logging and device fields in the YAML files are ignored by the new trainer.

## Training

### MulSMo-MLD

With the public MLD and 100-class style weights, start directly with

```bash
python train.py --batch-size 32 --epochs 600 --output outputs/mulsmo
```

The four style Transformer blocks, style projections and bidirectional connections are trainable. The content branch, VAE, CLIP and motion style encoder remain frozen. Each 100STYLE example is paired with a randomly drawn HumanML3D example for the content prior loss.

| Option | Default | Meaning |
| --- | ---: | --- |
| `--lr` | 0.00001 | AdamW learning rate |
| `--text-dropout` | 0.1 | Probability of using an empty content prompt |
| `--mask-ratio` | 0.1 | Probability of masking each style reference frame |
| `--prior-weight` | 1.0 | Weight of the HumanML3D noise loss, set to 0 to disable |
| `--workers` | 0 | Data loader workers per process |
| `--seed` | 42 | Seed for initialization, sampling and augmentation |

The objective is the 100STYLE noise MSE plus the weighted HumanML3D noise MSE, following Eq. 9. The prior weight is a configurable default for this release. Training uses 1,000 diffusion steps and gradient norm clipping at 1.0.

For a single machine with eight GPUs, the following uses 32 style examples per GPU, or 256 per optimizer step, plus the paired prior examples.

```bash
torchrun --standalone --nproc-per-node=8 train.py --batch-size 32 --output outputs/mulsmo-ddp
```

### Other training stages

```bash
# Train a new vanilla denoiser on HumanML3D using the VAE from mld.ckpt
python train.py --task mld --output outputs/mld

# Train a classifier on 47 filtered styles and report test accuracy
python train_style_classification.py --classes 47 --validate --output outputs/classifier47

# Train a 100-class encoder for use in either conditioning stage
python train_style_classification.py --classes 100 --output outputs/classifier100

# Train the style adaptor using the downloaded 100-class encoder
python train_style_adaptor.py --epochs 500 --output outputs/adaptor
```

The classifier uses cross-entropy and center loss. The adaptor freezes both encoders and trains only a three-layer MLP with symmetric contrastive loss. Repeated labels count as positives. Use at least two examples per process and batches with diverse styles.

To use your trained models, pass `--mld outputs/mld/last.pt` and/or `--style-encoder outputs/classifier100/last.pt` to the relevant command. A 47-class classifier cannot initialize the 100-class encoder.

### Resume

Every epoch, rank zero writes a temporary checkpoint and replaces `last.pt` after saving succeeds. A fresh run refuses to overwrite an existing checkpoint. Resume with the same task, initialization paths, seed and loss settings. The epoch count is the total target.

```bash
python train.py --output outputs/mulsmo --resume outputs/mulsmo/last.pt --epochs 600
```

Each checkpoint contains `args`, `epoch`, `optimizer` and `state_dict`. Model keys use the prefixes `denoiser.` for MulSMo, `vae.` and `denoiser.` for vanilla MLD, `style_encoder.` and `centers.` for classification, and `textproj.` for the adaptor. External CLIP weights stay separate.

## Offline tests

```bash
python -m pip install pytest
HF_HUB_OFFLINE=1 python -m pytest -q
```

The tests create synthetic motions, random model weights and a tiny local CLIP text model. They exercise padding, data checks, frozen parameters, zero-initialized control, all training stages and optimizer resume. These checks measure functional correctness only. Full training on the original datasets and CUDA scaling have not been validated here.

## Citation

```bibtex
@article{li2024mulsmo,
  title   = {{MulSMo}: Multimodal Stylized Motion Generation by Bidirectional Control Flow},
  author  = {Li, Zhe and He, Yisheng and Lei, Zhong and Shen, Weichao and Zuo, Qi and
             Qiu, Lingteng and Zhu, Shenhao and Dong, Zilong and Yang, Laurence T. and Yuan, Weihao},
  journal = {arXiv preprint arXiv:2412.09901},
  year    = {2024}
}
```

## Third-party materials

This code builds on MLD and uses CLIP, HumanML3D and 100STYLE. Datasets and checkpoints are distributed separately. Existing source notices still apply, including those in [geometry.py](mld/utils/geometry.py) and [the SMPL preparation utility](prepare/merge_smplh_mano.py). This repository does not grant a blanket license for those materials.
