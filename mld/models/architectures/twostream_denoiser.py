"""Single-stream MLD and bidirectionally controlled MulSMo-MLD."""

import torch
from torch import Tensor, nn

from mld.models.architectures.mld_style_encoder_test import StyleClassification
from mld.models.architectures.tools.embeddings import TimestepEmbedding, Timesteps
from mld.models.operator.cross_attention import (
    SkipTransformerEncoder,
    TransformerEncoderLayer,
    TwoStreamSkipTransformerEncoder,
)
from mld.models.operator.position_encoding import build_position_encoding


class MldDenoiser(nn.Module):
    """Keep the pretrained content path separate from the trainable style path."""

    def __init__(
        self,
        ablation=None,
        nfeats=263,
        condition="text",
        latent_dim=(1, 256),
        ff_size=1024,
        num_layers=9,
        num_heads=4,
        dropout=0.1,
        normalize_before=False,
        activation="gelu",
        flip_sin_to_cos=True,
        return_intermediate_dec=False,
        position_embedding="learned",
        arch="trans_enc",
        freq_shift=0,
        guidance_scale=7.5,
        guidance_uncondp=0.1,
        text_encoded_dim=768,
        nclasses=10,
        *,
        controlled=True,
        **kwargs,
    ):
        super().__init__()
        dim = self.latent_dim = latent_dim[-1]
        self.controlled = controlled
        self.content_frozen = False
        self.control_scale = 1.0
        self.time_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
        self.time_embedding = TimestepEmbedding(text_encoded_dim, dim)
        self.emb_proj = nn.Sequential(nn.ReLU(), nn.Linear(text_encoded_dim, dim))
        self.query_pos = build_position_encoding(
            dim, position_embedding=position_embedding
        )
        layer = TransformerEncoderLayer(
            dim, num_heads, ff_size, dropout, activation, normalize_before
        )
        encoder = (
            TwoStreamSkipTransformerEncoder if controlled else SkipTransformerEncoder
        )
        self.encoder = encoder(layer, num_layers, nn.LayerNorm(dim))
        if controlled:
            self.style_encoder = StyleClassification(
                nclasses=100, latent_dim=latent_dim
            )
            self.time_embedding_c = TimestepEmbedding(text_encoded_dim, dim)
            self.emb_proj_c = nn.Sequential(nn.ReLU(), nn.Linear(text_encoded_dim, dim))
            self.query_pos_c = build_position_encoding(
                dim, position_embedding=position_embedding
            )

    def style_modules(self):
        return (
            self.encoder.style_input_blocks,
            self.encoder.zero_convs_enc,
            self.encoder.zero_convs_enc_s,
            self.time_embedding_c,
            self.emb_proj_c,
            self.query_pos_c,
        )

    def freeze_content(self):
        self.content_frozen = True
        self.requires_grad_(False)
        for module in self.style_modules():
            module.requires_grad_(True)
        # No style layer consumes the content update after the last block.
        self.encoder.zero_convs_enc[-1].requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.content_frozen:
            super().train(False)
            for module in self.style_modules():
                module.train(mode)
        return self

    def style_encode(self, reference, lengths=None):
        return self.style_encoder(reference, lengths, stage="Encode")

    def forward(
        self,
        sample,
        timestep,
        encoder_hidden_states,
        texts=None,
        lengths=None,
        reference=None,
        style_text=None,
        style_text_emb=None,
        **kwargs,
    ):
        t = self.time_proj(timestep.expand(len(sample))).to(sample.dtype)
        sample = sample.transpose(0, 1)
        text = encoder_hidden_states.transpose(0, 1)
        content = self.query_pos(
            torch.cat((sample, self.time_embedding(t)[None], self.emb_proj(text)))
        )
        if self.controlled:
            style = style_text_emb if style_text_emb is not None else style_text
            if style is None:
                style = self.style_encode(reference, lengths)
            if not isinstance(style, Tensor) or style.shape != sample.shape[1:]:
                raise ValueError(
                    "Pass a motion reference or projected [batch, latent_dim] style features"
                )
            control = self.query_pos_c(
                torch.cat(
                    (
                        sample + style[None],
                        self.time_embedding_c(t)[None],
                        self.emb_proj_c(text),
                    )
                )
            )
            tokens = self.encoder(content, control, scale=self.control_scale)
        else:
            tokens = self.encoder(content)
        return (tokens[: len(sample)].transpose(0, 1),)


# Older experiment configurations used this name.
ControlMldDenoiser = MldDenoiser
