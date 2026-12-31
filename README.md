<h1 align="center">
  MulSMo: Multimodal Stylized Motion Generation<br>
  by Bidirectional Control Flow
</h1>

<p align="center">
  <strong>Accepted by Transactions on Image Processing</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2412.09901"><img src="https://img.shields.io/badge/arXiv-2412.09901-B31B1B.svg?logo=arxiv&amp;logoColor=white" alt="arXiv 2412.09901"></a>&nbsp;<a href="https://arxiv.org/pdf/2412.09901"><img src="https://img.shields.io/badge/%F0%9F%93%84%20Paper-PDF-2563EB.svg" alt="📄 Paper PDF"></a>
  <a href="#checkpoints"><img src="https://img.shields.io/badge/%F0%9F%A4%96%20Model-Weights-078572.svg" alt="🤖 Model weights"></a>&nbsp;<a href="#citation"><img src="https://img.shields.io/badge/%F0%9F%93%9A%20Cite-BibTeX-8250DF.svg" alt="📚 Cite with BibTeX"></a>
</p>

<p align="center">
  <a href="https://gentlefress.github.io/">Zhe Li</a><sup>1</sup> ·
  <a href="https://scholar.google.com/citations?user=UM4qFCsAAAAJ&amp;hl=en">Yisheng He</a><sup>2</sup> ·
  <a href="https://zhongleilz.github.io/">Lei Zhong</a><sup>3</sup> ·
  <a href="https://scholar.google.com/citations?user=7gTmYHkAAAAJ&amp;hl=zh-CN">Weichao Shen</a><sup>2</sup> ·
  <a href="https://hitsz-zuoqi.github.io/">Qi Zuo</a><sup>2</sup><br>
  <a href="https://lingtengqiu.github.io/">Lingteng Qiu</a><sup>2</sup> ·
  <a href="https://scholar.google.com/citations?user=oUGFmssAAAAJ&amp;hl=en">Shenhao Zhu</a><sup>2</sup> ·
  <a href="https://openreview.net/profile?id=~Zilong_Dong2">Zilong Dong</a><sup>2</sup> ·
  <a href="https://scholar.google.com/citations?user=a39Yz5cAAAAJ&amp;hl=en">Laurence T. Yang</a><sup>1†</sup> ·
  <a href="https://www.weihao-yuan.com/">Weihao Yuan</a><sup>2†</sup>
</p>

<p align="center">
  <sup>1</sup> Huazhong University of Science and Technology ·
  <sup>2</sup> Alibaba Group · <sup>3</sup> The University of Edinburgh<br>
  <sub>† Corresponding authors</sub>
</p>

<p align="center">
  <a href="#method">🧩&nbsp;Method</a> &nbsp;·&nbsp;
  <a href="#setup">🛠️&nbsp;Setup</a> &nbsp;·&nbsp;
  <a href="#data">🗂️&nbsp;Data</a> &nbsp;·&nbsp;
  <a href="#training">🚀&nbsp;Training</a> &nbsp;·&nbsp;
  <a href="#experiments">🎬&nbsp;Experiments</a> &nbsp;·&nbsp;
  <a href="#offline-tests">🧪&nbsp;Tests</a>
</p>

<p align="center">
  <a href="assets/framework.png"><img src="assets/framework.png" width="100%" alt="A trainable style network exchanges features with a frozen motion generator through zero-initialized linear layers"></a><br>
  <em><a href="https://arxiv.org/html/2412.09901v2#S1.F2">Figure 2</a> · Features flow in both directions between the trainable style network (green) and the frozen generator (blue).</em>
</p>

<a id="method"></a>

## 🧩 Method

**MulSMo** separates what a character does from how it moves. For example, the prompt “walks in a circle” specifies the path, while a dinosaur image supplies the style. A learned adaptor maps text and image features into the same space as motion references.

> [!NOTE]
> This repository provides the **MulSMo-MLD** training variant. The main experiments in the [paper](https://arxiv.org/pdf/2412.09901) use MaTLD with LaMP. The provided training scripts cover motion conditioning and text–motion adaptor training.

<a id="setup"></a>

## 🛠️ Setup

Run the commands from the repository root. Use a fresh Python environment with a PyTorch build suitable for your hardware. The CPU tests use PyTorch 2.6.0.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py --help
```

For CUDA, install the matching [PyTorch build](https://pytorch.org/get-started/locally/) before installing the remaining requirements. The trainer selects CUDA when available. Use `--device cpu` for local checks.

<a id="checkpoints"></a>

### 📦 Checkpoints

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

<a id="data"></a>

## 🗂️ Data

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

<a id="training"></a>

## 🚀 Training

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

<a id="experiments"></a>

## 🎬 Experiments

These qualitative results come from the [MulSMo paper](https://arxiv.org/pdf/2412.09901). Click any figure to view it at full resolution.

### Motion, text and image control

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" width="520" alt="Character animations driven by a chicken-like motion, the word Depressed, or a dinosaur image"></a><br>
  <em><a href="https://arxiv.org/html/2412.09901v2#S1.F1">Figure 1</a> · A reference motion, a text description or an image can supply the style.</em>
</p>

### Text and image prompts

<p align="center">
  <a href="assets/multimodal.png"><img src="assets/multimodal.png" width="100%" alt="Motion sequences generated from four text styles and four images, including a penguin and a dinosaur"></a><br>
  <em><a href="https://arxiv.org/html/2412.09901v2#S3.F6">Figure 6</a> · Style from text (top) and reference images (bottom).</em>
</p>

### Motion transfer on 100STYLE

Each column pairs a reference style with an action prompt. In the Dinosaur example, the prompt asks the character to sit down and then stand up.

<p align="center">
  <a href="assets/comparison.png"><img src="assets/comparison.png" width="100%" alt="Reference motions, SMooDi outputs and MulSMo outputs for four styles and action prompts"></a><br>
  <em><a href="https://arxiv.org/html/2412.09901v2#S3.F7">Figure 7</a> · Reference motions (top), SMooDi (middle) and MulSMo (bottom).</em>
</p>

<a id="offline-tests"></a>

## 🧪 Offline tests

```bash
python -m pip install pytest
HF_HUB_OFFLINE=1 python -m pytest -q
```

The tests create synthetic motions, random model weights and a tiny local CLIP text model. They exercise padding, data checks, frozen parameters, zero-initialized control, all training stages and optimizer resume. These checks measure functional correctness only. Full training on the original datasets and CUDA scaling have not been validated here.

<a id="citation"></a>

## 📚 Citation

```bibtex
@article{li2024mulsmo,
  title   = {{MulSMo}: Multimodal Stylized Motion Generation by Bidirectional Control Flow},
  author  = {Li, Zhe and He, Yisheng and Zhong, Lei and Shen, Weichao and Zuo, Qi and
             Qiu, Lingteng and Zhu, Shenhao and Dong, Zilong and Yang, Laurence T. and Yuan, Weihao},
  journal = {arXiv preprint arXiv:2412.09901},
  year    = {2024}
}
```

<a id="third-party-materials"></a>

## 📜 Third-party materials

This code builds on MLD and uses CLIP, HumanML3D and 100STYLE. Datasets and checkpoints are distributed separately. Existing source notices still apply, including those in [geometry.py](mld/utils/geometry.py) and [the SMPL preparation utility](prepare/merge_smplh_mano.py). This repository does not grant a blanket license for those materials.
