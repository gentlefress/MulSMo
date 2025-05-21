import torch
import os

from typing import List, Union
from torch import nn, Tensor
from torch.distributions.distribution import Distribution
from mld.model_qformer.q_former.QFormer_Base import QFormer_Base

class MLDTextEncoder(nn.Module):
    def __init__(self, num_query_token: int = 49,
                 vision_width: int = 1408,
                 cross_attention_freq: int = 2,
                 clip_dim: int = 768,
                 latent_dim: int = 512,
                 dropout: float = 0.1,
                 activation: str = "gelu",
                 **kwargs) -> None:

        super().__init__()

        self.Qformer, self.query_tokens = QFormer_Base.init_Qformer(
                    num_query_token=num_query_token, vision_width=vision_width, cross_attention_freq=cross_attention_freq
                )
        self.tokenizer = QFormer_Base.init_tokenizer()
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        print('Loading Qformer...')
        self._prepare_qformer()
        # self.embed_text = nn.Linear(self.clip_dim, self.latent_dim)
        self.text2former = nn.Linear(self.Qformer.config.hidden_size, 1408)
        self.text_proj = nn.Linear(clip_dim, latent_dim)

    def global_branch(self, x, mask):
        bs = x.shape[0]

        # Switch sequence and batch_size because the input of
        # Pytorch Transformer is [Sequence, Batch size, ...]
        x = x.permute(1, 0, 2)  # now it is [nframes, bs, latent_dim]

        # if self.vae:
        #     mu_token = torch.tile(self.mu_token, (bs,)).reshape(bs, -1)
        #     logvar_token = torch.tile(self.logvar_token, (bs,)).reshape(bs, -1)

        #     # adding the distribution tokens for all sequences
        #     xseq = torch.cat((mu_token[None], logvar_token[None], x), 0)

        #     # create a bigger mask, to allow attend to mu and logvar
        #     token_mask = torch.ones((bs, 2), dtype=bool, device=x.device)
        #     aug_mask = torch.cat((token_mask, mask), 1)
        # else:
        global_tokens = torch.tile(self.global_text_token,
                                   (bs, )).reshape(bs, -1)

        if self.is_cross_token:
            mean_tokens = torch.tile(self.mean_token, (bs, )).reshape(bs, -1)
            std_tokens = torch.tile(self.std_token, (bs, )).reshape(bs, -1)
            # adding the embedding token for all sequences
            xseq = torch.cat(
                (mean_tokens[None], std_tokens[None], global_tokens[None], x),
                0)

            # create a bigger mask, to allow attend to emb
            token_mask = torch.ones((bs, 3), dtype=bool, device=x.device)
            aug_mask = torch.cat((token_mask, mask), 1)
        else:
            # adding the embedding token for all sequences
            xseq = torch.cat((global_tokens[None], x), 0)

            # create a bigger mask, to allow attend to global
            token_mask = torch.ones((bs, 1), dtype=bool, device=x.device)
            aug_mask = torch.cat((token_mask, mask), 1)

        # add positional encoding
        xseq = self.sequence_pos_encoding(xseq)
        # content encode
        text_tokens = self.seqTransEncoder(xseq,
                                           src_key_padding_mask=~aug_mask)
        return text_tokens

    def action_branch(self, x, mask):
        bs = x.shape[0]
        mean_tokens = torch.tile(self.mean_token, (bs, )).reshape(bs, -1)
        std_tokens = torch.tile(self.std_token, (bs, )).reshape(bs, -1)

        # adding the embedding token for all sequences
        actionSeq = torch.cat((mean_tokens[None], std_tokens[None], x), 0)

        # create a bigger mask, to allow attend to emb
        token_mask = torch.ones((bs, 2), dtype=bool, device=x.device)
        aug_mask = torch.cat((token_mask, mask), 1)

        # Pass through the transformer decoder
        # with the latent vector for memory
        # add positional encoding
        actionSeq = self.sequence_pos_encoding(actionSeq)
        action_tokens = self.actionTransEncoder(actionSeq,
                                                src_key_padding_mask=~aug_mask)
        return action_tokens[0:2]
    def _prepare_qformer(self):
        # ckpt = torch.load('../SMooDi/experiments/net_best_acc.tar', map_location='cpu')
        # ckpt = torch.load('/mnt/cap/karong/t2m/momask-codes/checkpoints/kit/qformer_motion_b70_re_ep200_kit/model/net_best_acc.tar', map_location='cpu')
        ckpt = torch.load('../motion-latent-diffusion/net_best_acc.tar', map_location='cpu')
        base_ckpt = {k.replace("Qformer.", ""): v for k,
                    v in ckpt['motion_qformer'].items()}
        self.Qformer.load_state_dict(base_ckpt, strict=False)
        self.query_tokens = nn.Parameter(base_ckpt['query_tokens'])
    def forward(self, texts: List[str], device=None):
        text_tokens = self.tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=49,
            # max_length=32,
            return_tensors="pt",
        ).to(device)
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        text_output = self.text2former(text_output.last_hidden_state)
        text_atts = torch.ones(text_output.size()[:-1], dtype=torch.long).to(             # [bs, 49]
                text_output.device
        )
        query_tokens = self.query_tokens.expand(text_output.shape[0], -1, -1)              # [1, 32, 768] -> [bs, 32, 768]
        text_output = self.Qformer.bert(
            query_embeds=query_tokens,              # [bs, 49, 768]
            encoder_hidden_states=text_output,     # [bs, 49, 1408]
            encoder_attention_mask=text_atts,      # [bs, 49]
            use_cache=True,
            return_dict=True,
        )
        cond_vector = torch.mean(text_output.last_hidden_state, dim=1)
        # if force_mask:
        #     cond_vector = torch.cat([cond_vector, torch.zeros_like(cond_vector)], dim=0)
        # cond_vector = self.cond_emb(cond_vector)
        return cond_vector
    def get_last_hidden_state(self,
                              texts: List[str],
                              return_mask: bool = False
                              ):  #-> Union[Tensor, tuple[Tensor, Tensor]]:
        encoded_inputs = self.tokenizer(texts,
                                        return_tensors="pt",
                                        padding=True)
        output = self.text_model(**encoded_inputs.to(self.text_model.device))
        if not return_mask:
            return output.last_hidden_state
        return output.last_hidden_state, encoded_inputs.attention_mask.to(
            dtype=bool)
