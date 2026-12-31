"""Training objectives and initialization for the released MLD backbone."""

import random
from types import SimpleNamespace

import torch
from diffusers import DDIMScheduler
from torch import nn
from torch.nn import functional as F
from transformers import CLIPTextModelWithProjection, CLIPTokenizer

from mld.models.architectures.mld_style_encoder_test import StyleClassification
from mld.models.architectures.mld_vae import MldVae
from mld.models.architectures.twostream_denoiser import MldDenoiser


def load_weights(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return checkpoint.get("state_dict", checkpoint)


def component(state, prefix):
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def load_style(encoder, path):
    state = load_weights(path)
    for prefix in ("denoiser.style_encoder.", "style_encoder."):
        if component(state, prefix):
            state = component(state, prefix)
            break
    encoder.load_state_dict(state, strict=True)
    encoder.requires_grad_(False).eval()


def load_content(net, state):
    """Only newly added style weights may be missing from vanilla MLD."""
    weights = component(state, "denoiser.")
    weights.pop("mem_pos.pe", None)  # unused decoder position in the old MLD export
    result = net.load_state_dict(weights, strict=False)
    allowed = (
        "encoder.style_input_blocks.",
        "encoder.zero_convs_enc.",
        "encoder.zero_convs_enc_s.",
        "time_embedding_c.",
        "emb_proj_c.",
        "query_pos_c.",
        "style_encoder.",
    )
    missing = [k for k in result.missing_keys if not k.startswith(allowed)]
    if missing or result.unexpected_keys or any(k.startswith(allowed) for k in weights):
        raise ValueError(
            f"Expected vanilla MLD denoiser weights. Missing {missing}, "
            f"unexpected {result.unexpected_keys}. Use --resume for training checkpoints."
        )


class TextFeatures(nn.Module):
    def __init__(self, path, dimension):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(path)
        self.model = CLIPTextModelWithProjection.from_pretrained(path)
        if self.model.config.projection_dim != dimension:
            raise ValueError(
                f"{path} must provide {dimension}-dimensional projected CLIP features"
            )
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, texts):
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.model.config.max_position_embeddings,
            return_tensors="pt",
        )
        return self.model(**tokens.to(self.model.device)).text_embeds


class Diffusion(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.controlled = args.task == "mulsmo"
        self.prior_weight = args.prior_weight if self.controlled else 0
        self.text_dropout = args.text_dropout
        self.mask_ratio = args.mask_ratio
        self.vae = MldVae(
            SimpleNamespace(MLP_DIST=False, PE_TYPE="mld"),
            nfeats=263,
            arch="encoder_decoder",
        )
        state = load_weights(args.mld)
        self.vae.load_state_dict(component(state, "vae."), strict=True)
        self.vae.requires_grad_(False).eval()
        self.denoiser = MldDenoiser(controlled=self.controlled)
        if self.controlled:
            load_content(self.denoiser, state)
            load_style(self.denoiser.style_encoder, args.style_encoder)
            self.denoiser.freeze_content()
        del state
        self.text = TextFeatures(args.clip, 768)
        self.scheduler = DDIMScheduler(
            num_train_timesteps=1000,
            beta_start=0.00085,
            beta_end=0.012,
            beta_schedule="scaled_linear",
            clip_sample=False,
        )

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.text.eval()
        return self

    def noise_loss(self, batch):
        motion, lengths, texts, _ = batch
        with torch.no_grad():
            latent = self.vae.encode(motion, lengths)[0].transpose(0, 1)
            if self.training:
                texts = [
                    "" if random.random() < self.text_dropout else t for t in texts
                ]
            condition = self.text(texts).unsqueeze(1)
            t = torch.randint(
                self.scheduler.config.num_train_timesteps,
                (len(motion),),
                device=motion.device,
            )
            noise = torch.randn_like(latent)
            noisy = self.scheduler.add_noise(latent, noise, t)
            if self.controlled and self.training:
                # Mask whole frames only in the reference, never in the VAE input.
                mask = (
                    torch.rand(motion.shape[:2], device=motion.device) < self.mask_ratio
                )
                motion = motion.masked_fill(mask.unsqueeze(-1), 0)
        prediction = self.denoiser(
            noisy, t, condition, lengths=lengths, reference=motion
        )[0]
        return F.mse_loss(prediction, noise)

    def forward(self, batch):
        if self.prior_weight:
            style, prior = batch
            return self.noise_loss(style) + self.prior_weight * self.noise_loss(prior)
        return self.noise_loss(batch)


class Classifier(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.style_encoder = StyleClassification(nclasses=classes)
        # These legacy heads are kept for strict checkpoint compatibility.
        self.style_encoder.mem_pos.requires_grad_(False)
        self.style_encoder.classification_layers.requires_grad_(False)
        self.centers = nn.Embedding(classes, 256)

    def forward(self, batch):
        motion, lengths, _, labels = batch
        logits, features = self.style_encoder(motion, lengths, stage="Both")
        center_loss = (features - self.centers(labels)).square().sum(dim=-1).mean()
        return F.cross_entropy(logits, labels) + 0.001 * center_loss


def contrastive_loss(motion, text, labels, temperature=0.07):
    """Repeated style names in a batch are positives in both directions."""
    logits = F.normalize(motion) @ F.normalize(text).T / temperature
    positives = labels[:, None].eq(labels[None, :]).float()
    targets = positives / positives.sum(1, keepdim=True)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2


class Adaptor(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.style_encoder = StyleClassification(nclasses=100)
        load_style(self.style_encoder, args.style_encoder)
        self.text = TextFeatures(args.clip, 512)
        self.textproj = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
        )

    def train(self, mode=True):
        super().train(mode)
        self.style_encoder.eval()
        self.text.eval()
        return self

    def forward(self, batch):
        motion, lengths, texts, labels = batch
        with torch.no_grad():
            features = self.style_encoder(motion, lengths, stage="Encode")
            text = self.text(texts)
        return contrastive_loss(features, self.textproj(text), labels)
