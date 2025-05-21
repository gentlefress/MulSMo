import random
from einops import rearrange
import torch.nn as nn
from models.vq.encoder2d import Encoder, Decoder, Encoder2d, Decoder2d
from models.vq.residual_vq_multi import ResidualVQ
import torch
import torch.nn.functional as F
import numpy as np
class Phi(nn.Conv2d):
    def __init__(self, embed_dim, quant_resi):
        ks = 3
        super().__init__(in_channels=embed_dim, out_channels=embed_dim, kernel_size=ks, stride=1, padding=ks//2)
        self.resi_ratio = abs(quant_resi)
    def forward(self, h_BChw):
        return h_BChw.mul(1-self.resi_ratio) + super().forward(h_BChw).mul_(self.resi_ratio)
class PhiPartiallyShared(nn.Module):
    def __init__(self, qresi_ls: nn.ModuleList):
        super().__init__()
        self.qresi_ls = qresi_ls
        K = len(qresi_ls)
        self.ticks = np.linspace(1/3/K, 1-1/3/K, K) if K == 4 else np.linspace(1/2/K, 1-1/2/K, K)
    
    def __getitem__(self, at_from_0_to_1: float) -> Phi:
        return self.qresi_ls[np.argmin(np.abs(self.ticks - at_from_0_to_1)).item()]
    
    def extra_repr(self) -> str:
        return f'ticks={self.ticks}'
class RVQVAE(nn.Module):
    def __init__(self,
                 args,
                 input_width=263,
                 nb_code=1024,
                 code_dim=512,
                 output_emb_width=512,
                 down_t=3,
                 stride_t=2,
                 width=512,
                 depth=3,
                 dilation_growth_rate=3,
                 activation='relu',
                 norm=None):

        super().__init__()
        assert output_emb_width == code_dim
        self.code_dim = code_dim
        self.num_code = nb_code
        # self.quant = args.quantizer
        self.J = 22
        self.encoder = Encoder2d(20, 512, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        self.decoder2d = Decoder2d(20, 512, down_t, stride_t, width, depth,
                               dilation_growth_rate, activation=activation, norm=norm)
        quant_resi = 0.5
        self.quant_resi = PhiPartiallyShared(nn.ModuleList([(Phi(self.code_dim, quant_resi) if abs(quant_resi) > 1e-6 else nn.Identity()) for _ in range(4)]))
        rvqvae_config = {
            'num_quantizers': args.num_quantizers,
            'shared_codebook': args.shared_codebook,
            'quantize_dropout_prob': args.quantize_dropout_prob,
            'quantize_dropout_cutoff_index': 0,
            'nb_code': nb_code,
            'code_dim':code_dim, 
            'args': args,
        }
        self.config = rvqvae_config
        self.quantizer = ResidualVQ(**rvqvae_config)

    def preprocess(self, x):
        # (bs, T, Jx3) -> (bs, Jx3, T)
        x = x.permute(0, 2, 1).float()
        return x

    def postprocess(self, x):
        # (bs, Jx3, T) ->  (bs, T, Jx3)
        x = x.permute(0, 2, 1)
        return x
    def interp(self, x):
        N, T, _, _ = x.shape
        x = torch.nn.functional.pad(x, (0, 0, 1, 1))
        x_in = rearrange(x, 'b t j d -> b d t j')
        x_encoder = self.encoder(x_in[:, :, :-1, :])
        # print(x_encoder.shape)
        h = [1, 3, 6, 12, 24]
        w = [1, 6, 12, 24, 48]
        jmotions = []
        for i in range(len(h)):
            low_motion = F.interpolate(x_encoder, size=(w[i], h[i]), mode='area')
            code_idx, all_codes = self.quantizer.quantize(rearrange(low_motion, 'b d t j -> (b j) d t'), return_latent=True)
            upsample = F.interpolate(low_motion.view(N, -1, w[i], h[i]), size=(w[-1], h[-1]), mode='bicubic')
            x2d_out = self.decoder2d(upsample)
            T0 = x2d_out.size(1)
            B = x2d_out.size(0)
            jmotion = torch.zeros([B, T0, 263], device=x2d_out.device)
            jmotion[:, :, 0] = torch.mean(x2d_out[:, :, :-2, 0], dim=-1)
            jmotion[:, :, 1] = torch.mean(x2d_out[:, :, :-2, 1], dim=-1)
            jmotion[:, :, 2] = torch.mean(x2d_out[:, :, :-2, 2], dim=-1)
            jmotion[:, :, 3] = torch.mean(x2d_out[:, :, :-2, 3], dim=-1)
            jmotion[:, :, 4: 4 + (self.J - 1) * 3] = x2d_out[:, :, :-3, 4:7].reshape(B, T0, -1)
            jmotion[:, :, 4 + (self.J - 1) * 3: 4 + (self.J - 1) * 9] = x2d_out[:, :, :-3, 7:13].reshape(B, T0, -1)
            jmotion[:, :, 4 + (self.J - 1) * 9: 4 + (self.J - 1) * 9 + self.J * 3] = x2d_out[:, :, :-2, 13:16].reshape(B, T0, -1)
            jmotion[:, :, -4] = torch.mean(x2d_out[:, :, :-2, -4], dim=-1)
            jmotion[:, :, -3] = torch.mean(x2d_out[:, :, :-2, -3], dim=-1)
            jmotion[:, :, -2] = torch.mean(x2d_out[:, :, :-2, -2], dim=-1)
            jmotion[:, :, -1] = torch.mean(x2d_out[:, :, :-2, -1], dim=-1)
            jmotions.append(jmotion)
        return jmotions
    def encode(self, x):
        N, T, _, _ = x.shape
        x = torch.nn.functional.pad(x, (0, 0, 1, 1))
        x_in = rearrange(x, 'b t j d -> b d t j')
        x_encoder = self.encoder(x_in[:, :, :-1, :])
        # print(x_encoder.shape)
        h = [1, 3, 6, 12, 24]
        w = [1, 6, 12, 24, 48]
        code_resolution = []
        upsample_motion = []
        for i in range(len(h)):
            low_motion = F.interpolate(x_encoder, size=(w[i], h[i]), mode='area')
            code_idx, all_codes = self.quantizer.quantize(rearrange(low_motion, 'b d t j -> (b j) d t'), return_latent=True)
            if i < len(h) - 1:
                upsample = F.interpolate(all_codes[0].view(N, -1, w[i], h[i]), size=(w[-1], h[-1]), mode='bicubic')
                # upsample = self.quant_resi[0](F.interpolate(all_codes[0].view(N, -1, w[i], h[i]), size=(w[-1], h[-1]), mode='bicubic'))
                upsample = F.interpolate(upsample.view(N, -1, w[-1], h[-1]), size=(w[i+1], h[i+1]), mode='area')
                up_code, _ = self.quantizer.quantize(rearrange(upsample, 'b d t j -> (b j) d t'), return_latent=True)
                upsample_motion.append(up_code[..., 0].view(N, -1, w[i+1]))
            else:
                upsample = F.interpolate(all_codes[0].view(N, -1, w[i], h[i]), size=(w[-1], h[-1]), mode='bicubic')
                # upsample = self.quant_resi[1](F.interpolate(all_codes[0].view(N, -1, w[i], h[i]), size=(w[-1], h[-1]), mode='bicubic'))
                upsample = F.interpolate(upsample.view(N, -1, w[i], h[i]), size=(w[-1], h[-1]), mode='area')
                up_code, _ = self.quantizer.quantize(rearrange(upsample, 'b d t j -> (b j) d t'), return_latent=True)
                upsample_motion.append(up_code[..., 0].view(N, -1, w[-1]))
            # code_idx, _ = self.quantizer.quantize(rearrange(low_motion, 'b d t j -> (b j) d t'), return_latent=True)
            code_resolution.append(code_idx[..., 0].view(N, -1, w[i]))
        # print(code_idx.shape)
        # code_idx = code_idx.view(N, -1)
        # (N, T, Q)
        # print()
        # code_idx = code_idx.view(N, self.J+2, T // 4, -1)
        return code_idx, all_codes, code_resolution, upsample_motion

    def forward(self, x):
        # x_in = self.preprocess(x)
        x2d = torch.nn.functional.pad(x, (0, 0, 1, 1))
        x_in = rearrange(x2d, 'b t j d -> b d t j')
        # Encode
        x_encoder = self.encoder(x_in)
        B, D, T, _ = x_encoder.shape
        x2d_quantized, code_idx2d, commit_loss2d, perplexity2d = self.quantizer(rearrange(x_encoder, 'b d t j -> (b j) d t'), sample_codebook_temp=0.5)
        ## quantization
        # x_quantized, code_idx, commit_loss, perplexity, all_out = self.quantizer(x_encoder, sample_codebook_temp=0.5,
        #                                                                 force_dropout_index=0) #TODO hardcode
        # print(code_idx[0, :, 1])
        ## decoder
        x2d_quantized = x2d_quantized.reshape(B, (self.J+2)*D, T)
        x2d_quantized = x2d_quantized.view(B, D, T, -1)
        # h = [1, 3, 6, 12, 24]
        # w = [1, 6, 12, 24, 48]
        # multi_resolu = []
        # for i in range(len(h)):
        #     if i < len(h) - 1:
        #         upsample = self.quant_resi[0](F.interpolate(x2d_quantized, size=(w[-1], h[-1]), mode='bicubic'))
        #     else:
        #         upsample = self.quant_resi[1](F.interpolate(x2d_quantized, size=(w[-1], h[-1]), mode='bicubic'))
        #     multi_resolu.append(self.decoder2d(torch.cat([upsample, upsample[..., -1, :].unsqueeze(2)], dim=2)))
        x2d_out = self.decoder2d(rearrange(x2d_quantized.reshape(B, self.J+2, D, T), 'b j d t -> b d t j'))
        # # x_out = self.postprocess(x_decoder)
        # multi_resolu.append(x2d_out)
        # jmotions = []
        # for x2d_out in multi_resolu:
        x_out = rearrange(x2d_out, 'b t j d -> b t (j d)')
        T0 = x2d_out.size(1)
        jmotion = torch.zeros([B, T0, 263], device=x2d_out.device)
        jmotion[:, :, 0] = torch.mean(x2d_out[:, :, :-2, 0], dim=-1)
        jmotion[:, :, 1] = torch.mean(x2d_out[:, :, :-2, 1], dim=-1)
        jmotion[:, :, 2] = torch.mean(x2d_out[:, :, :-2, 2], dim=-1)
        jmotion[:, :, 3] = torch.mean(x2d_out[:, :, :-2, 3], dim=-1)
        jmotion[:, :, 4: 4 + (self.J - 1) * 3] = x2d_out[:, :, :-3, 4:7].reshape(B, T0, -1)
        jmotion[:, :, 4 + (self.J - 1) * 3: 4 + (self.J - 1) * 9] = x2d_out[:, :, :-3, 7:13].reshape(B, T0, -1)
        jmotion[:, :, 4 + (self.J - 1) * 9: 4 + (self.J - 1) * 9 + self.J * 3] = x2d_out[:, :, :-2, 13:16].reshape(B, T0, -1)
        jmotion[:, :, -4] = torch.mean(x2d_out[:, :, :-2, -4], dim=-1)
        jmotion[:, :, -3] = torch.mean(x2d_out[:, :, :-2, -3], dim=-1)
        jmotion[:, :, -2] = torch.mean(x2d_out[:, :, :-2, -2], dim=-1)
        jmotion[:, :, -1] = torch.mean(x2d_out[:, :, :-2, -1], dim=-1)
        return jmotion, commit_loss2d, perplexity2d

    def forward_decoder(self, x):
        x_d = self.quantizer.get_codes_from_indices(x)
        # x_d = x_d.view(1, -1, self.code_dim).permute(0, 2, 1).contiguous()
        x = x_d.sum(dim=0).permute(0, 2, 1)

        # decoder
        x_out = self.decoder(x)
        # x_out = self.postprocess(x_decoder)
        return x_out

class LengthEstimator(nn.Module):
    def __init__(self, input_size, output_size):
        super(LengthEstimator, self).__init__()
        nd = 512
        self.output = nn.Sequential(
            nn.Linear(input_size, nd),
            nn.LayerNorm(nd),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Dropout(0.2),
            nn.Linear(nd, nd // 2),
            nn.LayerNorm(nd // 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Dropout(0.2),
            nn.Linear(nd // 2, nd // 4),
            nn.LayerNorm(nd // 4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Linear(nd // 4, output_size)
        )

        self.output.apply(self.__init_weights)

    def __init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, text_emb):
        return self.output(text_emb)