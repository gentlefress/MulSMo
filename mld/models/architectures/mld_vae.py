from functools import reduce
from typing import List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor, nn
from torch.distributions.distribution import Distribution

from mld.models.architectures.tools.embeddings import TimestepEmbedding, Timesteps
from mld.models.operator import PositionalEncoding
from mld.models.operator.cross_attention import (
    SkipTransformerEncoder,
    SkipTransformerDecoder,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from mld.models.operator.position_encoding import build_position_encoding
from mld.utils.temos_utils import lengths_to_mask
"""
vae

skip connection encoder 
skip connection decoder

mem for each decoder layer
"""


class MldVae(nn.Module):

    def __init__(self,
                 ablation,
                 nfeats: int,
                 latent_dim: list = [1, 256],
                 ff_size: int = 1024,
                 num_layers: int = 9,
                 num_heads: int = 4,
                 dropout: float = 0.1,
                 arch: str = "all_encoder",
                 normalize_before: bool = False,
                 activation: str = "gelu",
                 position_embedding: str = "learned",
                 **kwargs) -> None:

        super().__init__()

        self.latent_size = latent_dim[0]
        self.latent_dim = latent_dim[-1]
        input_feats = nfeats
        output_feats = nfeats
        self.arch = arch
        self.mlp_dist = ablation.MLP_DIST
        self.pe_type = ablation.PE_TYPE

        if self.pe_type == "actor":
            self.query_pos_encoder = PositionalEncoding(
                self.latent_dim, dropout)
            self.query_pos_decoder = PositionalEncoding(
                self.latent_dim, dropout)
        elif self.pe_type == "mld":
            self.query_pos_encoder = build_position_encoding(
                self.latent_dim, position_embedding=position_embedding)
            self.query_pos_decoder = build_position_encoding(
                self.latent_dim, position_embedding=position_embedding)
        else:
            raise ValueError("Not Support PE type")

        encoder_layer = TransformerEncoderLayer(
            self.latent_dim,
            num_heads,
            ff_size,
            dropout,
            activation,
            normalize_before,
        )
        encoder_norm = nn.LayerNorm(self.latent_dim)
        self.encoder = SkipTransformerEncoder(encoder_layer, num_layers,
                                              encoder_norm)

        if self.arch == "all_encoder":
            decoder_norm = nn.LayerNorm(self.latent_dim)
            self.decoder = SkipTransformerEncoder(encoder_layer, num_layers,
                                                  decoder_norm)
        elif self.arch == "encoder_decoder":
            decoder_layer = TransformerDecoderLayer(
                self.latent_dim,
                num_heads,
                ff_size,
                dropout,
                activation,
                normalize_before,
            )
            decoder_norm = nn.LayerNorm(self.latent_dim)
            self.decoder = SkipTransformerDecoder(decoder_layer, num_layers,
                                                  decoder_norm)
        else:
            raise ValueError("Not support architecture!")

        if self.mlp_dist:
            self.global_motion_token = nn.Parameter(
                torch.randn(self.latent_size, self.latent_dim))
            self.dist_layer = nn.Linear(self.latent_dim, 2 * self.latent_dim)
        else:
            self.global_motion_token = nn.Parameter(
                torch.randn(self.latent_size * 2, self.latent_dim))

        self.skel_embedding = nn.Linear(input_feats, self.latent_dim)
        self.final_layer = nn.Linear(self.latent_dim, output_feats)

    def forward(self, features: Tensor, lengths: Optional[List[int]] = None):
        # Temp
        # Todo
        # remove and test this function
        print("Should Not enter here")

        z, dist = self.encode(features, lengths)
        feats_rst = self.decode(z, lengths)
        return feats_rst, z, dist

    def encode(
            self,
            features: Tensor,
            lengths: Optional[List[int]] = None
    ) -> Union[Tensor, Distribution]:
        if lengths is None:
            lengths = [len(feature) for feature in features]

        device = features.device

        bs, nframes, nfeats = features.shape
        mask = lengths_to_mask(lengths, device)

        x = features
        # Embed each human poses into latent vectors
        x = self.skel_embedding(x)

        # Switch sequence and batch_size because the input of
        # Pytorch Transformer is [Sequence, Batch size, ...]
        x = x.permute(1, 0, 2)  # now it is [nframes, bs, latent_dim]

        # Each batch has its own set of tokens
        dist = torch.tile(self.global_motion_token[:, None, :], (1, bs, 1))

        # create a bigger mask, to allow attend to emb
        dist_masks = torch.ones((bs, dist.shape[0]),
                                dtype=bool,
                                device=x.device)
        aug_mask = torch.cat((dist_masks, mask), 1)

        # adding the embedding token for all sequences
        xseq = torch.cat((dist, x), 0)

        if self.pe_type == "actor":
            xseq = self.query_pos_encoder(xseq)
            dist = self.encoder(xseq,
                                src_key_padding_mask=~aug_mask)[:dist.shape[0]]
        elif self.pe_type == "mld":
            xseq = self.query_pos_encoder(xseq)
            dist = self.encoder(xseq,
                                src_key_padding_mask=~aug_mask)[:dist.shape[0]]
            # query_pos = self.query_pos_encoder(xseq)
            # dist = self.encoder(xseq, pos=query_pos, src_key_padding_mask=~aug_mask)[
            #     : dist.shape[0]
            # ]

        # content distribution
        # self.latent_dim => 2*self.latent_dim
        if self.mlp_dist:
            tokens_dist = self.dist_layer(dist)
            mu = tokens_dist[:, :, :self.latent_dim]
            logvar = tokens_dist[:, :, self.latent_dim:]
        else:
            mu = dist[0:self.latent_size, ...]
            logvar = dist[self.latent_size:, ...]

        # resampling
        std = logvar.exp().pow(0.5)
        dist = torch.distributions.Normal(mu, std)
        latent = dist.rsample()
        return latent, dist

    def decode(self, z: Tensor, lengths: List[int]):
        mask = lengths_to_mask(lengths, z.device)
        bs, nframes = mask.shape

        queries = torch.zeros(nframes, bs, self.latent_dim, device=z.device)

        # todo
        # investigate the motion middle error!!!

        # Pass through the transformer decoder
        # with the latent vector for memory
        if self.arch == "all_encoder":
            xseq = torch.cat((z, queries), axis=0)
            z_mask = torch.ones((bs, self.latent_size),
                                dtype=bool,
                                device=z.device)
            augmask = torch.cat((z_mask, mask), axis=1)

            if self.pe_type == "actor":
                xseq = self.query_pos_decoder(xseq)
                output = self.decoder(
                    xseq, src_key_padding_mask=~augmask)[z.shape[0]:]
            elif self.pe_type == "mld":
                xseq = self.query_pos_decoder(xseq)
                output = self.decoder(
                    xseq, src_key_padding_mask=~augmask)[z.shape[0]:]
                # query_pos = self.query_pos_decoder(xseq)
                # output = self.decoder(
                #     xseq, pos=query_pos, src_key_padding_mask=~augmask
                # )[z.shape[0] :]

        elif self.arch == "encoder_decoder":
            if self.pe_type == "actor":
                queries = self.query_pos_decoder(queries)
                output = self.decoder(tgt=queries,
                                      memory=z,
                                      tgt_key_padding_mask=~mask).squeeze(0)
            elif self.pe_type == "mld":
                queries = self.query_pos_decoder(queries)
                # mem_pos = self.mem_pos_decoder(z)
                output = self.decoder(
                    tgt=queries,
                    memory=z,
                    tgt_key_padding_mask=~mask,
                    # query_pos=query_pos,
                    # pos=mem_pos,
                ).squeeze(0)
                # query_pos = self.query_pos_decoder(queries)
                # # mem_pos = self.mem_pos_decoder(z)
                # output = self.decoder(
                #     tgt=queries,
                #     memory=z,
                #     tgt_key_padding_mask=~mask,
                #     query_pos=query_pos,
                #     # pos=mem_pos,
                # ).squeeze(0)

        output = self.final_layer(output)
        # zero for padded area
        output[~mask.T] = 0
        # Pytorch Transformer: [Sequence, Batch size, ...]
        feats = output.permute(1, 0, 2)
        return feats
# from functools import reduce
# from typing import List, Optional, Union

# import numpy as np
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch import Tensor, nn
# from torch.distributions.distribution import Distribution

# from mld.models.architectures.tools.embeddings import TimestepEmbedding, Timesteps
# from mld.models.operator import PositionalEncoding
# from mld.models.operator.cross_attention import (
#     SkipTransformerEncoder,
#     SkipTransformerDecoder,
#     TransformerDecoder,
#     TransformerDecoderLayer,
#     TransformerEncoder,
#     TransformerEncoderLayer,
# )
# from mld.models.operator.position_encoding_style import build_position_encoding
# from mld.utils.temos_utils import lengths_to_mask
# from mld.models.architectures.mld_qformer import MLDTextEncoder
# from mld.model_qformer.q_former.basemodel import all_gather_with_grad, concat_all_gather
# """
# vae

# skip connection encoder 
# skip connection decoder

# mem for each decoder layer
# """

# t2m_kinematic_chain_for_train = [[1, 4, 7, 10, 0, 9, 13, 19, 14, 12, 20], 
#                                  [0, 3, 6, 9, 4, 7, 15, 17, 14, 16, 18], 
#                                  [2, 5, 8, 11, 14, 19, 16, 20, 3, 9, 10], 
#                                  [8, 12, 16, 18, 20, 15, 19, 4, 11, 0, 11], 
#                                  [8, 13, 15, 17, 19, 16, 20, 6, 9, 1, 10]]
# class MldVae(nn.Module):

#     def __init__(self,
#                  ablation,
#                  nfeats: int,
#                  latent_dim: list = [1, 256],
#                  ff_size: int = 1024,
#                  num_layers: int = 9,
#                  num_heads: int = 4,
#                  dropout: float = 0.1,
#                  arch: str = "all_encoder",
#                  normalize_before: bool = False,
#                  activation: str = "gelu",
#                  position_embedding: str = "learned",
#                  **kwargs) -> None:

#         super().__init__()

#         self.latent_size = latent_dim[0]
#         self.latent_dim = latent_dim[-1]
#         input_feats = 71
#         # input_feats = nfeats
#         output_feats = nfeats
#         self.arch = arch
#         self.mlp_dist = ablation.MLP_DIST
#         self.pe_type = ablation.PE_TYPE
#         self.t2m_kinematic_chain_for_train = []
#         t2m_kinematic_chain_for_train_addone = [[1, 4, 7, 10],
#                                                 [2, 5, 8, 11],
#                                                 [14, 16, 18, 20],
#                                                 [13, 17, 19, 21],
#                                                 [3, 9, 12, 15]]
        
#         for sub in t2m_kinematic_chain_for_train_addone:
#             self.t2m_kinematic_chain_for_train.append([i - 1 for i in sub])


#         if self.pe_type == "actor":
#             self.query_pos_encoder = PositionalEncoding(
#                 self.latent_dim, dropout)
#             self.query_pos_decoder = PositionalEncoding(
#                 self.latent_dim, dropout)
#         elif self.pe_type == "mld":
#             self.query_pos_encoder = build_position_encoding(
#                 self.latent_dim, position_embedding=position_embedding)
#             self.query_pos_decoder = build_position_encoding(
#                 self.latent_dim, position_embedding=position_embedding)
#         else:
#             raise ValueError("Not Support PE type")

#         encoder_layer = TransformerEncoderLayer(
#             self.latent_dim,
#             num_heads,
#             ff_size,
#             dropout,
#             activation,
#             normalize_before,
#         )
#         encoder_norm = nn.LayerNorm(self.latent_dim)
#         self.encoder = SkipTransformerEncoder(encoder_layer, num_layers,
#                                               encoder_norm)

#         if self.arch == "all_encoder":
#             decoder_norm = nn.LayerNorm(self.latent_dim)
#             self.decoder = SkipTransformerEncoder(encoder_layer, num_layers,
#                                                   decoder_norm)
#         elif self.arch == "encoder_decoder":
#             decoder_layer = TransformerDecoderLayer(
#                 self.latent_dim,
#                 num_heads,
#                 ff_size,
#                 dropout,
#                 activation,
#                 normalize_before,
#             )
#             decoder_norm = nn.LayerNorm(self.latent_dim)
#             self.decoder = SkipTransformerDecoder(decoder_layer, num_layers,
#                                                   decoder_norm)
#         else:
#             raise ValueError("Not support architecture!")

#         if self.mlp_dist:
#             self.global_motion_token = nn.Parameter(
#                 torch.randn(self.latent_size, self.latent_dim))
#             self.dist_layer = nn.Linear(self.latent_dim, 2 * self.latent_dim)
#         else:
#             # self.global_motion_token = nn.Parameter(
#             #     torch.randn(self.latent_size * 2, self.latent_dim))
#             self.global_motion_token = [nn.Parameter(
#                 torch.randn(self.latent_size * 2, self.latent_dim)) for _ in range(5)]
#             # self.global_motion_token = nn.Parameter(
#             #     torch.randn(self.latent_size * 2, 5, self.latent_dim))
#         self.skel_embedding = nn.Linear(input_feats, self.latent_dim)
#         self.final_layer = nn.Linear(self.latent_dim, output_feats)
#         # self.text_encoder = MLDTextEncoder()
#         # self.textproj = nn.Linear(768, self.latent_dim)
#         # for name, param in self.text_encoder.named_parameters():
#         #     param.requires_grad = False
#         # self.temp = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

#     def forward(self, features: Tensor, lengths: Optional[List[int]] = None, texts: Optional[List[int]] = None):
#         # Temp
#         # Todo
#         # remove and test this function
#         print("Should Not enter here")

#         z, dist, loss = self.encode(features, lengths, texts)
#         feats_rst = self.decode(z, lengths)
#         return feats_rst, z, dist, loss

#     def encode(
#             self,
#             features: Tensor,
#             lengths: Optional[List[int]] = None,
#             texts: Optional[List[int]] = None
#     ) -> Union[Tensor, Distribution]:
#         if lengths is None:
#             lengths = [len(feature) for feature in features]

#         device = features.device

#         bs, nframes, nfeats = features.shape
#         x = features.clone()
#         B, T = x.shape[0], x.shape[1]  # B：4，T: 64
#         root_feature = torch.cat((x[:, :, :4],x[:, :, 193:196]), dim=2)  # x[:,:,193:196]是root节点的速度。 root_feature.shape: torch.Size([4, 64, 7])
#         other_joint = torch.cat((x[:, :, 4:193],x[:, :, 196:259]), dim=2)   # other_joint.shape: torch.Size([4, 64, 252])
#         position = other_joint[:, :, :63].view(B, T, 21, 3)     # ric_data   position.shape: torch.Size([4, 64, 21, 3])
#         rotation = other_joint[:,:,63:189].view(B, T, 21, 6)  # rot_data   rotation.shape: torch.Size([4, 64, 21, 6])
#         velocity = other_joint[:, :, 189:].view(B, T, 21, 3)    # 除了root节点的 local_velocity   velocity.shape: torch.Size([4, 64, 21, 3])
#         other_joint_feature = torch.cat((torch.cat((position, rotation), dim=3), velocity),dim=3)  # other_joint_feature.shape: torch.Size([4, 64, 21, 12])
#         contact = x[:, :, 259:]   # contact.shape: torch.Size([4, 64, 4])       
#         h = None
#         # 5 is part number
#         for i in range(5):
#             shape = other_joint_feature.shape
#             idxs = self.t2m_kinematic_chain_for_train[i]
#             part_joint_feature = other_joint_feature[:, :, idxs, :]  # torch.Size([4, 64, len(idxs), 12])
#             padding_mean = part_joint_feature.mean(dim=2)  # torch.Size([4, 64, 12])
#             padding = padding_mean.repeat(1, 1, 5 - len(idxs))
#             part_joint_feature = part_joint_feature.view(shape[0], shape[1], -1)  # torch.Size([4, 64, 12 * len(idxs)])
#             out = torch.cat((torch.cat((torch.cat((root_feature, part_joint_feature),dim=2), contact),dim=2), padding), dim=2)  # part_all_feature.shape: torch.Size([64, 196, 71])
#             x = self.skel_embedding(out)
#             x = x.permute(1, 0, 2)  # now it is [nframes, bs, latent_dim]
#             mask = lengths_to_mask(lengths, device)
#             dist = torch.tile(self.global_motion_token[i][:, None, :], (1, bs, 1))
#             dist_masks = torch.ones((bs, dist.shape[0]),
#                                     dtype=bool,
#                                     device=x.device)
#             aug_mask = torch.cat((dist_masks, mask), 1)

#             # adding the embedding token for all sequences
#             xseq = torch.cat((dist.to(x.device), x), 0)
#             xseq = self.query_pos_encoder(xseq)
#             dist = self.encoder(xseq,
#                                 src_key_padding_mask=~aug_mask)[:dist.shape[0]]            
#             if i != 0:
#                 mu = torch.cat([mu, dist[0:self.latent_size, ...]], dim=0)   
#                 logvar = torch.cat([logvar, dist[self.latent_size:, ...]], dim=0)   
#             else:
#                 mu = dist[0:self.latent_size, ...]
#                 logvar = dist[self.latent_size:, ...]
#         # mask = lengths_to_mask(lengths, device)
#         # # mask = lengths_to_mask([length*5 for length in lengths], device)

#         # x = features
#         # x = self.skel_embedding(x)
#         # # x = self.skel_embedding(h)

#         # # Switch sequence and batch_size because the input of
#         # # Pytorch Transformer is [Sequence, Batch size, ...]
#         # x = x.permute(1, 0, 2)  # now it is [nframes, bs, latent_dim]
#         # # x = x.permute(2, 1, 0, 3).reshape(-1, bs, 256) # now it is [nframes, bs, latent_dim]

#         # # Each batch has its own set of tokens
#         # # dist = torch.tile(self.global_motion_token[:, None, :], (1, bs, 1))
#         # dist = torch.tile(self.global_motion_token[:, None, :, :], (1, bs, 1, 1)).view(-1, bs, x.size(-1))
#         # # create a bigger mask, to allow attend to emb
#         # dist_masks = torch.ones((bs, dist.shape[0]),
#         #                         dtype=bool,
#         #                         device=x.device)

#         # aug_mask = torch.cat((dist_masks, mask), 1)

#         # # adding the embedding token for all sequences
#         # xseq = torch.cat((dist, x), 0)

#         # if self.pe_type == "actor":
#         #     xseq = self.query_pos_encoder(xseq)
#         #     dist = self.encoder(xseq,
#         #                         src_key_padding_mask=~aug_mask)[:dist.shape[0]]
#         # elif self.pe_type == "mld":
#         #     xseq = self.query_pos_encoder(xseq)
#         #     dist = self.encoder(xseq,
#         #                         src_key_padding_mask=~aug_mask)[:dist.shape[0]]
#         #     # query_pos = self.query_pos_encoder(xseq)
#         #     # dist = self.encoder(xseq, pos=query_pos, src_key_padding_mask=~aug_mask)[
#         #     #     : dist.shape[0]
#         #     # ]

#         # # content distribution
#         # # self.latent_dim => 2*self.latent_dim
#         # if self.mlp_dist:
#         #     tokens_dist = self.dist_layer(dist)
#         #     mu = tokens_dist[:, :, :self.latent_dim]
#         #     logvar = tokens_dist[:, :, self.latent_dim:]
#         # else:
#         #     mu = dist[0:self.latent_size, ...]
#         #     logvar = dist[self.latent_size:, ...]
#             # mu = dist[0:5, ...]
#             # logvar = dist[5:, ...]            

#         # resampling
#         std = logvar.exp().pow(0.5)
#         dist = torch.distributions.Normal(mu, std)
#         latent = dist.rsample()

#         # contrastive learning 
#         # lat = F.normalize(latent[0], dim=-1, p=2)
#         # text_feat = self.text_encoder(texts, device)
#         # text_feat = self.textproj(text_feat)
#         # text_feat = F.normalize(text_feat, dim=-1, p=2)
#         # logits_per_mo_text = self.temp * lat @ text_feat.t()
#         # logits_per_text_mo = self.temp * text_feat @ lat.t()
#         # bs = lat.size(0)
#         # targets = torch.linspace(0, bs - 1, bs, dtype=int).to(
#         #     lat.device
#         # )
#         # loss_text = (F.cross_entropy(logits_per_mo_text, targets, label_smoothing=0.1) + \
#         #         F.cross_entropy(logits_per_text_mo, targets, label_smoothing=0.1)) / 2 
#         loss_text = 0.
#         # return latent, dist
#         return latent, dist, loss_text

#     def decode(self, z: Tensor, lengths: List[int]):
#         mask = lengths_to_mask(lengths, z.device)
#         bs, nframes = mask.shape

#         queries = torch.zeros(nframes, bs, self.latent_dim, device=z.device)

#         # todo
#         # investigate the motion middle error!!!

#         # Pass through the transformer decoder
#         # with the latent vector for memory
#         if self.arch == "all_encoder":
#             xseq = torch.cat((z, queries), axis=0)
#             z_mask = torch.ones((bs, self.latent_size),
#                                 dtype=bool,
#                                 device=z.device)
#             augmask = torch.cat((z_mask, mask), axis=1)

#             if self.pe_type == "actor":
#                 xseq = self.query_pos_decoder(xseq)
#                 output = self.decoder(
#                     xseq, src_key_padding_mask=~augmask)[z.shape[0]:]
#             elif self.pe_type == "mld":
#                 xseq = self.query_pos_decoder(xseq)
#                 output = self.decoder(
#                     xseq, src_key_padding_mask=~augmask)[z.shape[0]:]
#                 # query_pos = self.query_pos_decoder(xseq)
#                 # output = self.decoder(
#                 #     xseq, pos=query_pos, src_key_padding_mask=~augmask
#                 # )[z.shape[0] :]

#         elif self.arch == "encoder_decoder":
#             if self.pe_type == "actor":
#                 queries = self.query_pos_decoder(queries)
#                 output = self.decoder(tgt=queries,
#                                       memory=z,
#                                       tgt_key_padding_mask=~mask).squeeze(0)
#             elif self.pe_type == "mld":
#                 queries = self.query_pos_decoder(queries)
#                 # mem_pos = self.mem_pos_decoder(z)
#                 output = self.decoder(
#                     tgt=queries,
#                     memory=z,
#                     tgt_key_padding_mask=~mask,
#                     # query_pos=query_pos,
#                     # pos=mem_pos,
#                 ).squeeze(0)
#                 # query_pos = self.query_pos_decoder(queries)
#                 # # mem_pos = self.mem_pos_decoder(z)
#                 # output = self.decoder(
#                 #     tgt=queries,
#                 #     memory=z,
#                 #     tgt_key_padding_mask=~mask,
#                 #     query_pos=query_pos,
#                 #     # pos=mem_pos,
#                 # ).squeeze(0)

#         output = self.final_layer(output)
#         # zero for padded area
#         output[~mask.T] = 0
#         # Pytorch Transformer: [Sequence, Batch size, ...]
#         feats = output.permute(1, 0, 2)
#         return feats