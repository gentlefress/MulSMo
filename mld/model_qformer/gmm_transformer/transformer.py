import torch
import torch.nn as nn
import numpy as np
# from networks.layers import *
import torch.nn.functional as F
import clip
from einops import rearrange, repeat
import math
from random import random
from tqdm.auto import tqdm
from typing import Callable, Optional, List, Dict
from copy import deepcopy
from functools import partial
from models.gmm_transformer.tools import *
from torch.distributions.categorical import Categorical
from models.q_former.QFormer_Base import QFormer_Base
import warnings
from timm.models.layers import trunc_normal_
warnings.filterwarnings('ignore')
class Block(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(Block, self).__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x, attn_mask):

        x = self.ln_1(x)
        # a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        a, _ = self.attn(x, x, x, attn_mask=attn_mask, need_weights=False)
        x = x + a
        m = self.mlp(self.ln_2(x))
        x = x + m
        return x
class InputProcess(nn.Module):
    def __init__(self, input_feats, latent_dim):
        super().__init__()
        self.input_feats = input_feats
        self.latent_dim = latent_dim
        self.poseEmbedding = nn.Linear(self.input_feats, self.latent_dim)

    def forward(self, x):
        # [bs, ntokens, input_feats]
        x = x.permute((1, 0, 2)) # [seqen, bs, input_feats]
        # print(x.shape)
        x = self.poseEmbedding(x)  # [seqlen, bs, d]
        return x

class PositionalEncoding(nn.Module):
    #Borrow from MDM, the same as above, but add dropout, exponential may improve precision
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1) #[max_len, 1, d_model]

        self.register_buffer('pe', pe)

    def forward(self, x):
        # not used in the final model
        x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)

class OutputProcess_Bert(nn.Module):
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.transform_act_fn = F.gelu
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats) #Bias!

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        output = self.poseFinal(hidden_states)  # [seqlen, bs, out_feats]
        output = output.permute(1, 2, 0)  # [bs, c, seqlen]
        return output

class OutputProcess(nn.Module):
    def __init__(self, out_feats, latent_dim):
        super().__init__()
        self.dense = nn.Linear(latent_dim, latent_dim)
        self.transform_act_fn = F.gelu
        self.LayerNorm = nn.LayerNorm(latent_dim, eps=1e-12)
        self.poseFinal = nn.Linear(latent_dim, out_feats) #Bias!

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.dense(hidden_states)
        hidden_states = self.transform_act_fn(hidden_states)
        hidden_states = self.LayerNorm(hidden_states)
        output = self.poseFinal(hidden_states)  # [seqlen, bs, out_feats]
        output = output.permute(1, 2, 0)  # [bs, e, seqlen]
        return output


class GMMTransformer(nn.Module):
    def __init__(self, vq_model, code_dim, cond_mode, latent_dim=512, embed_dim=256, ff_size=1024, num_layers=12,
                 num_heads=6, dropout=0.1, clip_dim=512, cond_drop_prob=0.1,
                 clip_version=None, opt=None, vq_opt=None, **kargs):
        super(GMMTransformer, self).__init__()
        print(f'latent_dim: {latent_dim}, ff_size: {ff_size}, nlayers: {num_layers}, nheads: {num_heads}, dropout: {dropout}')

        self.code_dim = code_dim
        self.latent_dim = latent_dim
        self.embed_dim = embed_dim
        self.dropout = dropout
        self.opt = opt
        self.vq_opt = vq_opt
        self.cond_mode = cond_mode
        self.cond_drop_prob = cond_drop_prob
        self.vqvae = vq_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.training = True
        if self.cond_mode == 'action':
            assert 'num_actions' in kargs
        self.num_actions = kargs.get('num_actions', 1)
        # initilize Q-former and motion encoder
        self.Qformer, self.query_tokens = QFormer_Base.init_Qformer(
            num_query_token=32, vision_width=1408, cross_attention_freq=2
        )
        self.query_tokens.requires_grad_(False)
        self.motion_encoder = QFormer_Base.init_motion_encoder("motion_encoder", self.vq_opt, self.vq_opt.dataset_name)
        self.tokenizer = QFormer_Base.init_tokenizer()
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        self._prepare_qformer()
        '''
        Preparing Networks
        '''
        # use motion encoder not transformer to encode motion
        self.input_process = InputProcess(self.code_dim, self.latent_dim)
        self.position_enc = PositionalEncoding(self.latent_dim, self.dropout)
        # self.token_emb = nn.Embedding(opt.num_tokens, self.code_dim)
        # seqTransEncoderLayer = nn.TransformerEncoderLayer(d_model=self.embed_dim,
        #                                                   nhead=4,
        #                                                   dim_feedforward=ff_size,
        #                                                   dropout=dropout,
        #                                                   activation='gelu')
        # self.motion_encoder = nn.TransformerEncoder(seqTransEncoderLayer,
        #                                              num_layers=self.num_layers)
        # self.text_proj = nn.Linear(clip_dim, 1408)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, 1408)
        self.query_proj = nn.Linear(self.Qformer.config.hidden_size, self.latent_dim)
        self.sos = torch.nn.Parameter(torch.zeros(1, self.latent_dim))
        nn.init.normal_(self.sos)
        self.layers = nn.ModuleList()
        for _ in range(self.num_layers):
            self.layers.append(Block(self.latent_dim, self.num_heads))

        self.output_process = OutputProcess_Bert(out_feats=opt.num_tokens, latent_dim=latent_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, self.latent_dim))
        trunc_normal_(self.mask_token, std=.02)
        self.apply(self.__init_weights)
        '''
        Preparing frozen weights
        '''
        # for name, param in self.motion_encoder.named_parameters():             # PIT frozen 1
        #     param.requires_grad = False
        for name, param in self.vqvae.named_parameters():
            param.requires_grad = False
        for name, param in self.Qformer.named_parameters():
            param.requires_grad = False
        self.end_token = torch.tensor(vq_opt.nb_code)
        
        # if self.cond_mode == 'text':
        #     print('Loading CLIP...')
        #     clip_version = 'ViT-B/32'
        #     self.clip_model = self.load_and_freeze_clip(clip_version)
    def load_and_freeze_clip(self, clip_version):
        clip_model, clip_preprocess = clip.load(clip_version, device='cpu',
                                                jit=False)  # Must set jit=False for training
        # Cannot run on cpu
        clip.model.convert_weights(
            clip_model)  # Actually this line is unnecessary since clip by default already on float16
        # Date 0707: It's necessary, only unecessary when load directly to gpu. Disable if need to run on cpu

        # Freeze CLIP weights
        clip_model.eval()
        for p in clip_model.parameters():
            p.requires_grad = False

        return clip_model
    def load_and_freeze_token_emb(self, codebook):
        '''
        :param codebook: (c, d)
        :return:
        '''
        assert self.training, 'Only necessary in training mode'
        c, d = codebook.shape
        self.token_emb.weight = nn.Parameter(torch.cat([codebook, torch.zeros(size=(2, d), device=codebook.device)], dim=0)) #add two dummy tokens, 0 vectors
        self.token_emb.requires_grad_(False)
        # self.token_emb.weight.requires_grad = False
        # self.token_emb_ready = True
        print("Token embedding initialized!")

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
    def _prepare_qformer(self):
        ckpt = torch.load('checkpoints/t2m/qformer_encnf_b100/model/net_best_acc.tar', map_location='cpu')
        base_ckpt = {k.replace("Qformer.", ""): v for k,
                    v in ckpt['motion_qformer'].items()}
        # encoder_ckpt = {}
        # for k, v in ckpt['motion_qformer'].items():
        #     if k.startswith('motion_encoder.'):
        #         encoder_ckpt[k.replace("motion_encoder.", "")] = v
        # self.motion_encoder.load_state_dict(encoder_ckpt, strict=True)
        self.Qformer.load_state_dict(base_ckpt, strict=False)
        self.query_tokens = nn.Parameter(base_ckpt['query_tokens'])
    def parameters_wo_clip(self):
        return [p for name, p in self.named_parameters() if not name.startswith('clip_model.')]
    def mask_cond(self, cond, force_mask=False):
        bs, seq_len, d =  cond.shape
        if force_mask:
            return torch.zeros_like(cond)
        elif self.training and self.cond_drop_prob > 0.:
            mask = torch.bernoulli(torch.ones(bs, seq_len, device=cond.device) * self.cond_drop_prob).view(bs, seq_len, 1)
            return cond * (1. - mask)
        else:
            return cond

    def trans_forward(self, motion, cond, attn_mask, force_mask=False):
        '''
        :param motion: (b, seqlen, dim)
        :attn_mask: (seq_len, seqlen), all positions are TRUE else FALSE to guide the autoregressive process
        :param cond: (b, seq_len1, embed_dim)
        :param force_mask: boolean
        :return:
            -logits: (b, num_token, seqlen)
        '''
        # CFG
        cond = self.mask_cond(cond, force_mask=force_mask)
        x_in = motion.permute(0, 2, 1)
        labels = self.vqvae.encode(motion)
        x = self.motion_encoder(x_in)
        # (b, seqlen, d) -> (seqlen, b, latent_dim)
        x = x.permute(0, 2, 1)
        x = self.input_process(x)
        # mask = torch.bernoulli(0.5 * torch.ones(x.shape,
        #                              device=x.device))
        # mask = mask.round().to(dtype=torch.int64)
        # mask_token = self.mask_token.expand(x.size(0), -1, -1)
        # x = mask * x + (1 - mask) * mask_token
        # x = self.position_enc(x)
        cond_vec = cond.permute(1, 0, 2)
        sos = self.sos.expand(x.size(1), -1, -1).permute(1, 0, 2)
        xseq = torch.cat([cond_vec, sos, x], dim=0) #(seqlen+1, b, latent_dim)
        xseq = self.position_enc(xseq)
        h = xseq.clone()
        for layer in self.layers:
            h = layer(h, attn_mask)
        # output = self.seqTransEncoder(xseq, src_key_padding_mask=padding_mask)[1:] #(seqlen, b, e)
        logits = self.output_process(h) #(seqlen, b, e) -> (b, ntoken, seqlen)
        return logits, labels

    def forward(self, motion, text, m_lens):
        '''
        :param ids: (b, n)
        :param y: raw text for cond_mode=text, (b, ) for cond_mode=action
        :m_lens: (b,)
        :return:
        '''
        bs, ntokens, _ = motion.shape
        device = motion.device
        text_tokens = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt",
        ).to(motion.device)
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        # text features to Q-Former, projection is not initilized
        text_feats = self.text_proj(text_output.last_hidden_state)
        # query_output = self.Qformer.bert(
        #     query_embeds=query_tokens,
        #     encoder_hidden_states=text_feats,
        #     encoder_attention_mask=text_tokens.attention_mask,
        #     return_dict=True,
        # )
        query_tokens = self.query_tokens.expand(motion.shape[0], -1, -1)

        # CLIP text encoder
        # text = clip.tokenize(text, truncate=True).to(device)
        # x = self.clip_model.token_embedding(text).type(self.clip_model.dtype)  # [batch_size, n_ctx, d_model]
        # x = x + self.clip_model.positional_embedding.type(self.clip_model.dtype)
        # x = x.permute(1, 0, 2)  # NLD -> LND
        # x = self.clip_model.transformer(x)
        # x = x.permute(1, 0, 2)  # LND -> NLD
        # x = self.clip_model.ln_final(x).type(self.clip_model.dtype)
        # text_feats = self.text_proj(x.type(query_tokens.dtype))
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=text_feats,
            encoder_attention_mask=torch.ones(text_feats.size()[:-1]).to(motion.device),
            return_dict=True,
        )
        # condition to latent dim, projection is not initilized
        cond = self.query_proj(query_output.last_hidden_state)
        # Positions that are PADDED are ALL FALSE
        # non_pad_mask = lengths_to_mask(m_lens, ntokens) #(b, n)
        # ids = torch.where(non_pad_mask, ids, self.pad_id)
        seq_len = ntokens // 4
        attn_mask = torch.full(
            (seq_len+1, seq_len+1), -float("Inf"), device=cond.device, dtype=query_tokens.dtype
        ).to(torch.bool)
        num_mask = int((seq_len + 1 - 10) * 0.7)
        with torch.no_grad():
            attn_mask = torch.triu(attn_mask, diagonal=1)

            # column wise
            overall_mask = np.hstack([
                np.zeros(seq_len + 1 - 10 - num_mask),
                np.ones(num_mask),
            ])
            np.random.shuffle(overall_mask)
            overall_mask = np.hstack([
                np.zeros(10),
                overall_mask,
            ])
            overall_mask = torch.from_numpy(
                overall_mask).to(torch.bool).to(cond.device)

            eye_mask = torch.eye(seq_len + 1).to(torch.bool).to(cond.device)
            attn_mask = attn_mask | overall_mask.unsqueeze(0) & ~eye_mask
        attn_cond = torch.ones(cond.size(1)+seq_len+1, cond.size(1)).to(torch.bool).to(attn_mask.device)
        attn_moti = torch.zeros(cond.size(1), seq_len+1).to(torch.bool).to(attn_mask.device)
        attn_mask = torch.cat([attn_cond.to(attn_mask.device), torch.cat([attn_moti.to(attn_mask.device), ~attn_mask], dim=0)],dim=1)
        logits, labels = self.trans_forward(motion, cond, attn_mask, force_mask=False)
        # add
        # add
        end_token = self.end_token.unsqueeze(0).expand(text_feats.size(0), -1).to(labels.device)
        # pred_ids = []
        # for i in range(bs):
        #     labels_ebs = torch.cat([labels[i][:m_lens[i]+1], end_token[i]], dim=-1)
        #     logit_ebs = logits[i][:, cond.size(1):cond.size(1)+m_lens[i]+2].transpose(1, 0)
        #     if i == 0:
        #         # ce_loss, pred_id, acc = cal_performance(logit_ebs, labels_ebs)
        #         ce_loss, pred_id, acc = cal_performance(logit_ebs, labels_ebs, ignore_index=self.vq_opt.nb_code)
        #     else:
        #         # loss, pred, acc_pred = cal_performance(logit_ebs, labels_ebs)
        #         loss, pred, acc_pred = cal_performance(logit_ebs, labels_ebs, ignore_index=self.vq_opt.nb_code)
        #         acc += acc_pred
        #         ce_loss += loss
        #     pred_ids.append(pred_id)
        # ce_loss, pred_id, acc = cal_performance(logits[:, :, text_feats.size(1):], labels, ignore_index=self.vq_opt.nb_code)
        ce_loss, pred_id, acc = cal_performance(logits[:, :, cond.size(1):-1], labels, ignore_index=self.vq_opt.nb_code)

        # return torch.mean(ce_loss), pred_ids, acc / bs
        return ce_loss, pred_id, acc

    def forward_with_cond_scale(self,
                                motion_ids,
                                cond_vector,
                                attn_mask,
                                cond_scale=3,
                                force_mask=False):
        # bs = motion_ids.shape[0]
        # if cond_scale == 1:
        if force_mask:
            return self.trans_forward(motion_ids, cond_vector, padding_mask, force_mask=True)

        logits, labels = self.trans_forward(motion_ids, cond_vector, padding_mask)
        if cond_scale == 1:
            return logits

        aux_logits = self.trans_forward(motion_ids, cond_vector, padding_mask, force_mask=True)

        scaled_logits = aux_logits + (logits - aux_logits) * cond_scale
        return scaled_logits
    @torch.no_grad()
    @eval_decorator
    def generate(self,
                 conds,
                 m_lens,
                #  motion,
                #  timesteps: int,
                #  cond_scale: int,
                 temperature=1,
                 topk_filter_thres=0.9,
                 gsample=False,
                 force_mask=False
                 ):
        # print(self.opt.num_quantizers)
        # assert len(timesteps) >= len(cond_scales) == self.opt.num_quantizers

        device = next(self.parameters()).device
        seq_len = max(m_lens)
        batch_size = len(m_lens)


        if self.cond_mode == 'text':
            with torch.no_grad():
                text_tokens = self.tokenizer(
                    conds,
                    padding="max_length",
                    truncation=True,
                    max_length=32,
                    return_tensors="pt",
                ).to(device)
                text_output = self.Qformer.bert(
                    text_tokens.input_ids,
                    attention_mask=text_tokens.attention_mask,
                    return_dict=True,
                )
                # # text features to Q-Former, projection is not initilized
                text_feats = self.text_proj(text_output.last_hidden_state)
                query_tokens = self.query_tokens.expand(text_feats.shape[0], -1, -1)
                query_output = self.Qformer.bert(
                    query_embeds=query_tokens,
                    encoder_hidden_states=text_feats,
                    encoder_attention_mask=text_tokens.attention_mask,
                    return_dict=True,
                )

                # CLIP  text encoder
                # text = clip.tokenize(conds, truncate=True).to(device)
                # query_tokens = self.query_tokens.expand(text.shape[0], -1, -1)
                # x = self.clip_model.token_embedding(text).type(self.clip_model.dtype)  # [batch_size, n_ctx, d_model]
                # x = x + self.clip_model.positional_embedding.type(self.clip_model.dtype)
                # x = x.permute(1, 0, 2)  # NLD -> LND
                # x = self.clip_model.transformer(x)
                # x = x.permute(1, 0, 2)  # LND -> NLD
                # x = self.clip_model.ln_final(x).type(self.clip_model.dtype)
                # text_feats = self.text_proj(x.type(query_tokens.dtype))
                # query_output = self.Qformer.bert(
                #     query_embeds=query_tokens,
                #     encoder_hidden_states=text_feats,
                #     encoder_attention_mask=torch.ones(text_feats.size()[:-1]).to(text_feats.device),
                #     return_dict=True,
                # )
        # print(padding_mask.shape, )
        cond = self.query_proj(query_output.last_hidden_state)
        # Start from all tokens being masked
        # ids = torch.where(padding_mask, self.pad_id, self.mask_id)
        # scores = torch.where(padding_mask, 1e5, 0.)        
        cond = self.mask_cond(cond, force_mask=force_mask).permute(1, 0, 2)
        cond_len = cond.size(0)
        sos = self.sos.unsqueeze(0)
        # sos = self.sos.expand(batch_size, -1, -1)
        starting_temperature = temperature
        id_pre = []
        for t in range(seq_len + 1):
            if t == 0:
                x_in = torch.cat([cond, sos], dim=0)
            else:
                output_embed = self.vqvae.vqvae.quantizer.dequantize(pred_ids).unsqueeze(1)
                output_embed = self.input_process(output_embed)
                x_in = torch.cat([x_in, output_embed], dim=0)
            h = x_in.clone()
            # add
            h = self.position_enc(h)
            # add
            for layer in self.layers:
                h = layer(h, attn_mask=None)
            #  add
            # output_embed = h[-1, :, :].unsqueeze(0)
            # # add
            logits = self.output_process(h)
            # logits = logits[:, :, -1]
            # probs = F.softmax(logits, dim=-1)
            # _, idx = torch.topk(probs, k=1, dim=-1)
            filtered_logits = top_k(logits[:, :, -1], topk_filter_thres, dim=-1)
            # temperature is annealed, gradually reducing temperature as well as randomness
            if gsample:  # use gumbel_softmax sampling
                # print("1111")
                pred_ids = gumbel_sample(filtered_logits, temperature=temperature, dim=-1)  # (b, seqlen)
            else:  # use multinomial sampling
                probs = F.softmax(filtered_logits / temperature, dim=-1)  # (b, seqlen, ntoken)
                # print(temperature, starting_temperature, steps_until_x0, timesteps)
                # print(probs / temperature)
                pred_ids = Categorical(probs).sample()  # (b, seqlen)
            id_pre.append(pred_ids)
        ids = torch.cat(id_pre, dim=0)
        return ids


    @torch.no_grad()
    @eval_decorator
    def edit(self,
             conds,
             tokens,
             m_lens,
             timesteps: int,
             cond_scale: int,
             temperature=1,
             topk_filter_thres=0.9,
             gsample=False,
             force_mask=False,
             edit_mask=None,
             padding_mask=None,
             ):

        assert edit_mask.shape == tokens.shape if edit_mask is not None else True
        device = next(self.parameters()).device
        seq_len = tokens.shape[1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
        elif self.cond_mode == 'uncond':
            cond_vector = torch.zeros(1, self.latent_dim).float().to(device)
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        if padding_mask == None:
            padding_mask = ~lengths_to_mask(m_lens, seq_len)

        # Start from all tokens being masked
        if edit_mask == None:
            mask_free = True
            ids = torch.where(padding_mask, self.pad_id, tokens)
            edit_mask = torch.ones_like(padding_mask)
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            scores = torch.where(edit_mask, 0., 1e5)
        else:
            mask_free = False
            edit_mask = edit_mask & ~padding_mask
            edit_len = edit_mask.sum(dim=-1)
            ids = torch.where(edit_mask, self.mask_id, tokens)
            scores = torch.where(edit_mask, 0., 1e5)
        starting_temperature = temperature

        for timestep, steps_until_x0 in zip(torch.linspace(0, 1, timesteps, device=device), reversed(range(timesteps))):
            # 0 < timestep < 1
            rand_mask_prob = 0.16 if mask_free else self.noise_schedule(timestep)  # Tensor

            '''
            Maskout, and cope with variable length
            '''
            # fix: the ratio regarding lengths, instead of seq_len
            num_token_masked = torch.round(rand_mask_prob * edit_len).clamp(min=1)  # (b, )

            # select num_token_masked tokens with lowest scores to be masked
            sorted_indices = scores.argsort(
                dim=1)  # (b, k), sorted_indices[i, j] = the index of j-th lowest element in scores on dim=1
            ranks = sorted_indices.argsort(dim=1)  # (b, k), rank[i, j] = the rank (0: lowest) of scores[i, j] on dim=1
            is_mask = (ranks < num_token_masked.unsqueeze(-1))
            # is_mask = (torch.rand_like(scores) < 0.8) * ~padding_mask if mask_free else is_mask
            ids = torch.where(is_mask, self.mask_id, ids)

            '''
            Preparing input
            '''
            # (b, num_token, seqlen)
            logits = self.forward_with_cond_scale(ids, cond_vector=cond_vector,
                                                  padding_mask=padding_mask,
                                                  cond_scale=cond_scale,
                                                  force_mask=force_mask)

            logits = logits.permute(0, 2, 1)  # (b, seqlen, ntoken)
            # print(logits.shape, self.opt.num_tokens)
            # clean low prob token
            filtered_logits = top_k(logits, topk_filter_thres, dim=-1)

            '''
            Update ids
            '''
            # if force_mask:
            temperature = starting_temperature
            # else:
            # temperature = starting_temperature * (steps_until_x0 / timesteps)
            # temperature = max(temperature, 1e-4)
            # print(filtered_logits.shape)
            # temperature is annealed, gradually reducing temperature as well as randomness
            if gsample:  # use gumbel_softmax sampling
                # print("1111")
                pred_ids = gumbel_sample(filtered_logits, temperature=temperature, dim=-1)  # (b, seqlen)
            else:  # use multinomial sampling
                # print("2222")
                probs = F.softmax(filtered_logits / temperature, dim=-1)  # (b, seqlen, ntoken)
                # print(temperature, starting_temperature, steps_until_x0, timesteps)
                # print(probs / temperature)
                pred_ids = Categorical(probs).sample()  # (b, seqlen)

            # print(pred_ids.max(), pred_ids.min())
            # if pred_ids.
            ids = torch.where(is_mask, pred_ids, ids)

            '''
            Updating scores
            '''
            probs_without_temperature = logits.softmax(dim=-1)  # (b, seqlen, ntoken)
            scores = probs_without_temperature.gather(2, pred_ids.unsqueeze(dim=-1))  # (b, seqlen, 1)
            scores = scores.squeeze(-1)  # (b, seqlen)

            # We do not want to re-mask the previously kept tokens, or pad tokens
            scores = scores.masked_fill(~edit_mask, 1e5) if mask_free else scores.masked_fill(~is_mask, 1e5)

        ids = torch.where(padding_mask, -1, ids)
        # print("Final", ids.max(), ids.min())
        return ids

    @torch.no_grad()
    @eval_decorator
    def edit_beta(self,
                  conds,
                  conds_og,
                  tokens,
                  m_lens,
                  cond_scale: int,
                  force_mask=False,
                  ):

        device = next(self.parameters()).device
        seq_len = tokens.shape[1]

        if self.cond_mode == 'text':
            with torch.no_grad():
                cond_vector = self.encode_text(conds)
                if conds_og is not None:
                    cond_vector_og = self.encode_text(conds_og)
                else:
                    cond_vector_og = None
        elif self.cond_mode == 'action':
            cond_vector = self.enc_action(conds).to(device)
            if conds_og is not None:
                cond_vector_og = self.enc_action(conds_og).to(device)
            else:
                cond_vector_og = None
        else:
            raise NotImplementedError("Unsupported condition mode!!!")

        padding_mask = ~lengths_to_mask(m_lens, seq_len)

        # Start from all tokens being masked
        ids = torch.where(padding_mask, self.pad_id, tokens)  # Do not mask anything

        '''
        Preparing input
        '''
        # (b, num_token, seqlen)
        logits = self.forward_with_cond_scale(ids,
                                              cond_vector=cond_vector,
                                              cond_vector_neg=cond_vector_og,
                                              padding_mask=padding_mask,
                                              cond_scale=cond_scale,
                                              force_mask=force_mask)

        logits = logits.permute(0, 2, 1)  # (b, seqlen, ntoken)

        '''
        Updating scores
        '''
        probs_without_temperature = logits.softmax(dim=-1)  # (b, seqlen, ntoken)
        tokens[tokens == -1] = 0  # just to get through an error when index = -1 using gather
        og_tokens_scores = probs_without_temperature.gather(2, tokens.unsqueeze(dim=-1))  # (b, seqlen, 1)
        og_tokens_scores = og_tokens_scores.squeeze(-1)  # (b, seqlen)

        return og_tokens_scores
