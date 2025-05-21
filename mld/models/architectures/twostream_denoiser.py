import torch
import torch.nn as nn
from mld.models.architectures.tools.embeddings import (TimestepEmbedding,
                                                       Timesteps)
from mld.models.operator import PositionalEncoding
from mld.models.operator.cross_attention import (SkipTransformerEncoder,
                                                 SkipAdaINTransformerEncoder,
                                                 AdaInNorm,
                                                 TransformerDecoder,
                                                 TransformerEncoderTemporalLayer,
                                                 TransformerAdaINEncoderLayer,
                                                 TransformerDecoderLayer,
                                                 TransformerEncoder,
                                                 TransformerEncoderLayer,
                                                 TwoStreamSkipTransformerEncoder)
from mld.models.operator.position_encoding import build_position_encoding
from mld.utils.temos_utils import lengths_to_mask
import torch.nn.functional as F
from torch import Tensor, nn
from typing import List, Optional, Union
from torch.distributions.distribution import Distribution
from mld.models.architectures.mld_style_encoder_test import StyleClassification
import numpy as np
from mld.models.operator.tcn import TemporalConvNet
from diffusers.models.attention import Attention as CrossAttention
from functools import partial
from mld.models.architectures.mld_qformer import MLDTextEncoder
import clip
from PIL import Image
class StyleEmbeddingModule(nn.Module):
    def __init__(self, style_embed_dim=256):
        super(StyleEmbeddingModule, self).__init__()
        # Learnable embedding for f_m with a dimension of style_embed_dim
        # style_embed_dim = 256
        self.f_m_embedding = nn.Parameter(torch.randn(256))
        self.transformer_blocks = CrossAttention(
                query_dim=256,
                heads=2,
                dim_head=256,
                dropout=0.1,
                bias=False,
                upcast_attention=False,
            )

        # Learnable matrix M_s to project f_m to the final style feature f_s
        self.M_s = nn.Linear(256, 256)

    def forward(self, style_feature):
        # Project vision feature to style dimension
        # Adding the learnable embedding f_m to the style feature
        # Assuming f_m needs to be broadcasted to the batch dimension of style_feature
        f_m = self.f_m_embedding.unsqueeze(0).expand(style_feature.size(1), -1).unsqueeze(0)

        style_feature_combined = torch.cat((style_feature, f_m), dim=0)
        # Pass through transformer blocks
        transformed_feature = self.transformer_blocks(style_feature_combined)
        # Extract only the portion corresponding to f_m_embedding
        f_m_transformed = transformed_feature[-f_m.size(0):,:,:]
        # Apply learnable matrix M_s
        style_feature_final = self.M_s(f_m_transformed)
        return style_feature_final
    
def shuffle_segments(tensor, segment_length,noise_probability=0.2,mask_probability=0.4, mask_ratio=0.2):
    if tensor.dim() != 3:
        raise ValueError("Input tensor must be 3-dimensional")

    C, T, H = tensor.size()
    
    # if torch.rand(1).item() < mask_probability:

    #     mask = torch.bernoulli(torch.full((C, T, 1), 1 - mask_ratio)).to(tensor.device, tensor.dtype)
    #     tensor = tensor * mask

    num_segments = T // segment_length

    shuffled_tensor = tensor.clone()

    for i in range(num_segments):
        start = i * segment_length
        end = start + segment_length
        shuffled_indices = torch.randperm(segment_length) + start
        shuffled_tensor[:, start:end, :] = tensor[:, shuffled_indices, :]

    # noise_std = 0.02
    # if torch.rand(1).item() < noise_probability:
    #     noise = torch.randn_like(shuffled_tensor) * noise_std
    #     noisy_tensor = shuffled_tensor + noise
    # else:
    #     noisy_tensor = shuffled_tensor

    return shuffled_tensor

def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module


class MldDenoiser(nn.Module):

    def __init__(self,
                 ablation,
                 nfeats: int = 263,
                 condition: str = "text",
                 latent_dim: list = [1, 256],
                 clip_dim: int = 512,
                 ff_size: int = 1024,
                 num_layers: int = 6,
                 num_heads: int = 4,
                 dropout: float = 0.1,
                 normalize_before: bool = False,
                 activation: str = "gelu",
                 flip_sin_to_cos: bool = True,
                 return_intermediate_dec: bool = False,
                 position_embedding: str = "learned",
                 arch: str = "trans_enc",
                 freq_shift: int = 0,
                 guidance_scale: float = 7.5,
                 guidance_uncondp: float = 0.1,
                 text_encoded_dim: int = 768,
                 nclasses: int = 10,
                 **kwargs) -> None:

        super().__init__()

        self.latent_dim = latent_dim[-1]
        self.clip_dim = clip_dim
        self.text_encoded_dim = text_encoded_dim
        self.condition = condition
        self.abl_plus = False
        self.ablation_skip_connection = ablation.SKIP_CONNECT
        self.diffusion_only = ablation.VAE_TYPE == "no"
        self.arch = arch
        self.pe_type = ablation.DIFF_PE_TYPE
        self.control_scale = 1.0
        # emb proj
        self.style_encoder = StyleClassification(nclasses=100, use_temporal_atten=False)
        if self.condition in ["text", "text_uncond"]:
            # text condition
            # project time from text_encoded_dim to latent_dim
            self.time_proj = Timesteps(text_encoded_dim, flip_sin_to_cos,
                                       freq_shift)
            # self.time_proj_c = Timesteps(text_encoded_dim, flip_sin_to_cos,
            #                            freq_shift)                                       
            self.time_embedding = TimestepEmbedding(text_encoded_dim,
                                                    self.latent_dim)
            self.time_embedding_c = TimestepEmbedding(text_encoded_dim, self.latent_dim)                                                    
            # project time+text to latent_dim
            if text_encoded_dim != self.latent_dim:
                # todo 10.24 debug why relu
                self.emb_proj = nn.Sequential(
                    nn.ReLU(), nn.Linear(text_encoded_dim, self.latent_dim))
                self.emb_proj_c = nn.Sequential(
                    nn.ReLU(), nn.Linear(text_encoded_dim, self.latent_dim))                    
        self.query_pos = build_position_encoding(
            self.latent_dim, position_embedding=position_embedding)
        self.query_pos_c = build_position_encoding(
            self.latent_dim, position_embedding=position_embedding)            
        if self.ablation_skip_connection:
            # use DETR transformer
            encoder_layer = TransformerEncoderLayer(
                self.latent_dim,
                num_heads,
                ff_size,
                dropout,
                activation,
                normalize_before,
            )
            encoder_norm = nn.LayerNorm(self.latent_dim)
            self.encoder = TwoStreamSkipTransformerEncoder(encoder_layer,
                                                    num_layers, encoder_norm)
        print('Loading CLIP...')
        clip_version = 'ViT-B/32'
        self.text_encoder, self.clip_preprocess = self.load_and_freeze_clip(clip_version)    
        self.textproj = nn.Sequential(
            nn.Linear(self.clip_dim, self.clip_dim),  
            nn.ReLU(),                               
            nn.Linear(self.clip_dim, self.latent_dim), 
            nn.ReLU(),                               
            nn.Linear(self.latent_dim, self.latent_dim) 
        )
        self._prepare_adaptor()
    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu',
                                                jit=False)  # Must set jit=False for training
        clip.model.convert_weights(clip_model)
        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model, clip_preprocess
    def encode_text(self, raw_text):
        device = next(self.parameters()).device
        text = clip.tokenize(raw_text, truncate=True).to(device)
        feat_clip_text = self.text_encoder.encode_text(text).float()
        return feat_clip_text         
    def encode_image(self):
        device = next(self.parameters()).device
        image = self.clip_preprocess(Image.open("bear.jpg")).unsqueeze(0).to(device)        
        image_feat = self.text_encoder.encode_image(image)
        image_feat = self.textproj(image_feat.to(torch.float32))
        return image_feat
    def _prepare_adaptor(self):
        ckpt = torch.load('./experiments/mld/style_classification_contra_tld/style_encoder_robust471000.pt', map_location='cpu')
        base_ckpt = {}
        for k, v in ckpt.items():
            if k.startswith('textproj.'):
                base_ckpt[k.replace('textproj.', '')] = v
        self.textproj.load_state_dict(base_ckpt, strict=True)
    def forward(self,
                sample,
                timestep,
                encoder_hidden_states,
                texts=None,
                lengths=None,
                reference=None,
                style_text=None,
                **kwargs):
        # 0.  dimension matching
        # sample [latent_dim[0], batch_size, latent_dim] <= [batch_size, latent_dim[0], latent_dim[1]]
        sample = sample.permute(1, 0, 2)
        if style_text is not None:
            # text_emb = self.encode_text(style_text)
            # style_emb = self.textproj(text_emb).unsqueeze(0)
            style_emb = self.encode_image().unsqueeze(0)
            style_emb = F.normalize(style_emb, dim=-1, p=2)
            style_emb = self.style_encoder(style_emb, stage="Encode", skip=True)
        else:
            style_emb = self.style_encode(reference) 
        # contrastive learning
        # loss_text = 0.01
        # if texts is not None:
        #     text_feat = self.lamp(texts, style_emb.device)
        #     text_feat = self.textproj(text_feat)
        #     lat = F.normalize(style_emb, dim=-1, p=2)
        #     text_feat = F.normalize(text_feat, dim=-1, p=2)
        #     logits_per_mo_text = self.temp * lat @ text_feat.t()
        #     logits_per_text_mo = self.temp * text_feat @ lat.t()
        #     bs = lat.size(0)
        #     targets = torch.linspace(0, bs - 1, bs, dtype=int).to(
        #         lat.device
        #     )
        #     loss_text = (F.cross_entropy(logits_per_mo_text, targets, label_smoothing=0.1) + \
        #             F.cross_entropy(logits_per_text_mo, targets, label_smoothing=0.1)) / 2        
        style = sample + style_emb
        # 0. check lengths for no vae (diffusion only)
        if lengths not in [None, []]:
            mask = lengths_to_mask(lengths, sample.device)
            mask_s = lengths_to_mask(lengths, style.device)

        # 1. time_embedding
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timestep.expand(sample.shape[1]).clone()
        time_emb = self.time_proj(timesteps)
        time_emb = time_emb.to(dtype=sample.dtype)
        # [1, bs, latent_dim] <= [bs, latent_dim]
        time_emb = self.time_embedding_c(time_emb) * self.control_scale ** 0.3 + self.time_embedding(time_emb) * (1 - self.control_scale ** 0.3)
        # time_emb = self.time_embedding(time_emb)
        time_emb = time_emb.unsqueeze(0)
        # time_emb_c = self.time_proj_c(timesteps)
        # time_emb_c = time_emb_c.to(dtype=sample.dtype)
        # time_emb_c = self.time_embedding_c(time_emb_c)
        # time_emb_c = time_emb_c.unsqueeze(0)        
        # 2. condition + time embedding
        if self.condition in ["text", "text_uncond"]:
            # text_emb [seq_len, batch_size, text_encoded_dim] <= [batch_size, seq_len, text_encoded_dim]
            encoder_hidden_states = encoder_hidden_states.permute(1, 0, 2)
            text_emb = encoder_hidden_states  # [num_words, bs, latent_dim]
            if self.text_encoded_dim != self.latent_dim:
                text_emb_latent = self.emb_proj(text_emb)
                text_emb_latent_c = self.emb_proj_c(text_emb)
            emb_latent = torch.cat((time_emb, text_emb_latent), 0)
            # emb_latent_c = torch.cat((time_emb_c, text_emb_latent_c), 0)
            emb_latent_c = torch.cat((time_emb, text_emb_latent_c), 0)
        xseq = torch.cat((sample, emb_latent), axis=0)
        xseq_s = torch.cat((style, emb_latent_c), axis=0)
        xseq = self.query_pos(xseq)
        xseq_s = self.query_pos_c(xseq_s)
        tokens = self.encoder(xseq, xseq_s)
        sample = tokens[:sample.shape[0]]
        sample = sample.permute(1, 0, 2)

        # return (sample, loss_text)
        return (sample, )
    def style_encode(
            self,
            reference: Tensor,
            lengths: Optional[List[int]] = None
    ) -> Union[Tensor, Distribution]:
        #reference: [64, 196, 263]
        
        reference = shuffle_segments(reference,16)
        
        #reference: [64, 196, 263]
        # output, dynamic = self.style_encoder(reference,lengths,stage="Encode")
        output = self.style_encoder(reference,lengths,stage="Encode")
        # output = self.style_emb(output)

        return output        

class ControlMldDenoiser(nn.Module):

    def __init__(self,
                 ablation,
                 nfeats: int = 263,
                 condition: str = "text",
                 latent_dim: list = [1, 256],
                 ff_size: int = 1024,
                 num_layers: int = 6,
                 num_heads: int = 4,
                 dropout: float = 0.1,
                 normalize_before: bool = False,
                 activation: str = "gelu",
                 flip_sin_to_cos: bool = True,
                 return_intermediate_dec: bool = False,
                 position_embedding: str = "learned",
                 arch: str = "trans_enc",
                 freq_shift: int = 0,
                 guidance_scale: float = 7.5,
                 guidance_uncondp: float = 0.1,
                 text_encoded_dim: int = 768,
                 nclasses: int = 10,
                 **kwargs) -> None:

        super().__init__()
        input_feats = nfeats
        self.latent_dim = latent_dim[-1]
        self.text_encoded_dim = text_encoded_dim
        self.condition = condition
        self.abl_plus = False
        self.ablation_skip_connection = ablation.SKIP_CONNECT
        self.diffusion_only = ablation.VAE_TYPE == "no"
        self.arch = arch
        self.pe_type = ablation.DIFF_PE_TYPE
        self.latent_size = latent_dim[0]
        self.is_adain = ablation.IS_ADAIN
        self.alpha = 1.0
        self.is_test = ablation.TEST
        self.is_test_walk = ablation.TEST_WALK
        self.clip_dim = 7
        self.is_style_text = ablation.IS_STYLE_TEXT
        
        #MLD
        if text_encoded_dim != self.latent_dim:
                # todo 10.24 debug why relu
                self.emb_proj = nn.Sequential(nn.ReLU(), nn.Linear(text_encoded_dim, self.latent_dim))

        if self.is_style_text:
            self.style_text_proj = nn.Sequential(nn.ReLU(), nn.Linear(text_encoded_dim, self.latent_dim))

        self.query_pos = build_position_encoding(
            self.latent_dim, position_embedding=position_embedding)
        self.mem_pos = build_position_encoding(
            self.latent_dim, position_embedding=position_embedding)
        
        self.mld_denoiser = MldDenoiser(ablation,
                 nfeats,
                 condition,
                 latent_dim,
                 ff_size,
                 num_layers,
                 num_heads,
                 dropout,
                 normalize_before,
                 activation,
                 flip_sin_to_cos,
                 return_intermediate_dec,
                 position_embedding,
                 arch,
                 freq_shift,
                 guidance_scale,
                 guidance_uncondp,
                 text_encoded_dim,
                 nclasses,
                 **kwargs)
        
        # self.mld_denoiser.eval()
        # self.tcn = self.tcn = TemporalConvNet(263, [256])
        # self.style_emb = StyleEmbeddingModule()
        self.adaIN = AdaInNorm(self.latent_dim,self.latent_dim)
        #CMLD

        self.skel_embedding = nn.Linear(input_feats, self.latent_dim)
        self.global_motion_token = nn.Parameter(
                torch.randn(self.latent_size * 2, self.latent_dim))

        self.time_proj_c = Timesteps(text_encoded_dim, flip_sin_to_cos,freq_shift)
        self.time_embedding_c = TimestepEmbedding(text_encoded_dim,self.latent_dim)
        num_block = (num_layers-1)//2
        self.zero_convs = zero_module(nn.ModuleList([nn.Linear(self.latent_dim, self.latent_dim) for _ in range(num_block)]))

        encoder_norm_c = nn.LayerNorm(self.latent_dim)

        # if self.is_adain:
        #     encoder_layer_c = TransformerAdaINEncoderLayer(
        #         self.latent_dim,
        #         num_heads,
        #         ff_size,
        #         dropout,
        #         activation,
        #         normalize_before,
        #     )
        #     self.encoder_c = SkipAdaINTransformerEncoder(encoder_layer_c,num_layers, encoder_norm_c,return_intermediate=True)
        # else:
        encoder_layer_c = TransformerEncoderLayer(
            self.latent_dim,
            num_heads,
            ff_size,
            dropout,
            activation,
            normalize_before,
        )

        self.encoder_c = SkipTransformerEncoder(encoder_layer_c,num_layers, encoder_norm_c,return_intermediate=True)
    def freeze_mld_parameters(self):
        print("Freeze the parameters of MLD")
        for param in self.mld_denoiser.parameters():
            param.requires_grad = False
        
        self.mld_denoiser.eval()

    def freeze_for_style_porj_parameters(self):
        print("Freeze all the parameters, except of style_text_proj")
        for param in self.parameters():
            param.requires_grad = False

        for name, param in self.style_text_proj.named_parameters():
            param.requires_grad = True


    def freeze_style_encoder_parameters(self):
        print("Freeze the parameters of style_encoder")
        for param in self.style_encoder.parameters():
            param.requires_grad = False

    def cmld_forward(self,
                sample,
                timestep,
                encoder_hidden_states,
                lengths=None,
                reference=None,
                style_text_emb=None,
                **kwargs):
        
        sample = sample.permute(1, 0, 2)
        
        # if isinstance(style_text_emb, torch.Tensor):
        #     style_emb = self.style_text_encode(style_text_emb)
        # elif style_text_emb is None:
        # style_emb, dynamic_style_emb = self.style_encode(reference) 

        # 0. check lengths for no vae (diffusion only)
        if lengths not in [None, []]:
            mask = lengths_to_mask(lengths, sample.device)
        timesteps = timestep.expand(sample.shape[1]).clone()
        time_emb = self.time_proj_c(timesteps)
        time_emb = time_emb.to(dtype=sample.dtype)
        # [1, bs, latent_dim] <= [bs, latent_dim]
        time_emb = self.time_embedding_c(time_emb).unsqueeze(0)

        # 2. condition + time embedding
        # text_emb [seq_len, batch_size, text_encoded_dim] <= [batch_size, seq_len, text_encoded_dim]
        encoder_hidden_states = encoder_hidden_states.permute(1, 0, 2)
        text_emb = encoder_hidden_states  # [num_words, bs, latent_dim]
        # textembedding projection
        # _,_,current_dim = text_emb.shape
        if self.text_encoded_dim != self.latent_dim:
                # [1 or 2, bs, latent_dim] <= [1 or 2, bs, text_encoded_dim]
            text_emb_latent = self.emb_proj(text_emb)
        else:
            text_emb_latent = text_emb

        if self.abl_plus:
            emb_latent = time_emb + text_emb_latent
        else:
            emb_latent = torch.cat((time_emb, text_emb_latent), 0)
        # self.is_training = False
        # if self.is_adain == False:
            # if self.is_test and style_emb.shape[0] != 1:
            #     style_emb = style_emb.repeat(2, 1)

            # style_emb [bs,256]
            # sample [1,bs,256]
        sample += self.alpha * style_emb
        # sample += self.alpha * style_emb + dynamic_style_emb

        xseq = torch.cat((sample, emb_latent), axis=0)
        xseq = self.query_pos(xseq)
        output = self.encoder_c(xseq)
        # else:           
        #     style_emb = torch.cat((time_emb,style_emb.unsqueeze(0)), 0)
        #     style_emb = torch.cat((sample, style_emb), axis=0)
        #     style_emb = self.query_pos(style_emb)

        #     xseq = torch.cat((sample, emb_latent), axis=0)
        #     xseq = self.query_pos(xseq)
            
        #     output = self.encoder_c(xseq, style=style_emb)

        control = []
        for i,module in enumerate(self.zero_convs):
            control.append(module(output[i]))
        
        control = torch.stack(control)

        return control
    
    def forward(self,
                sample,
                timestep,
                encoder_hidden_states,
                lengths=None,
                reference=None,
                # style_text_emb=None,
                **kwargs):
        
        control = None

        # if reference is not None:
        #     control = self.cmld_forward(sample,
        #         timestep,
        #         encoder_hidden_states, #encoder_hidden_states, 
        #         lengths,
        #         reference=reference,
        #         **kwargs)
            # elif style_text_emb is not None:
            #     control = self.cmld_forward(sample,
            #         timestep,
            #         encoder_hidden_states, #encoder_hidden_states, 
            #         lengths,
            #         style_text_emb=style_text_emb,
            #         **kwargs)
        
        output = self.mld_denoiser(sample,
                    timestep,
                    encoder_hidden_states,
                    lengths,
                    control,
                    **kwargs)

        return output
    