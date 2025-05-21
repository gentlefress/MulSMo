# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
DETR Transformer class.
Copy-paste from torch.nn.Transformer with modifications:
    * positional encodings are passed in MHattention
    * extra LN at the end of encoder is removed
    * decoder returns a stack of activations from all decoding layers
"""
import copy
from typing import List, Optional
from numpy import block

import torch
import torch.nn.functional as F
from torch import Tensor, nn
import math

from diffusers.models.attention import Attention as CrossAttention, FeedForward, AdaLayerNorm
def zero_module(module):
    """
    Zero out the parameters of a module and return it.
    """
    for p in module.parameters():
        p.detach().zero_()
    return module
    
def conv_nd(dims, *args, **kwargs):
    """
    Create a 1D, 2D, or 3D convolution module.
    """
    if dims == 1:
        return nn.Conv1d(*args, **kwargs)
    elif dims == 2:
        return nn.Conv2d(*args, **kwargs)
    elif dims == 3:
        return nn.Conv3d(*args, **kwargs)
    raise ValueError(f"unsupported dimensions: {dims}")    
class BlendedAttention(nn.Module):
    def __init__(self, content_dim, style_dim, num_heads=1, lambda_val=0.5, dropout_rate=0.1):
        super(BlendedAttention, self).__init__()
        self.num_heads = num_heads
        self.lambda_val = lambda_val
        self.dim_per_head = content_dim // num_heads
        self.dropout = nn.Dropout(dropout_rate)

        # Linear layers for transforming content inputs
        self.query_content = nn.Linear(content_dim, content_dim)
        self.key_content = nn.Linear(content_dim, content_dim)
        self.value_content = nn.Linear(content_dim, content_dim)

        # Linear layers for transforming style inputs
        self.key_style = nn.Linear(style_dim, content_dim)  # Adjust the output dimension to match content_dim
        self.value_style = nn.Linear(style_dim, content_dim)  # Adjust the output dimension to match content_dim

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward(self, content, style,pos):
        # Split input into multiple heads and project
        def split_heads(x, dim_per_head):
            return x.view(x.shape[0], -1, self.num_heads, dim_per_head).transpose(1, 2)

        # Project the queries, keys, and values for content
        content_q = content_k = self.with_pos_embed(content, pos)
        qc = split_heads(self.query_content(content_q), self.dim_per_head)
        kc = split_heads(self.key_content(content_k), self.dim_per_head)
        vc = split_heads(self.value_content(content), self.dim_per_head)

        # Project the keys and values for style
        style_k = self.with_pos_embed(style, pos)
        ks = split_heads(self.key_style(style_k), self.dim_per_head)
        vs = split_heads(self.value_style(style), self.dim_per_head)

        # Calculate the scaled dot products for style and content
        style_attention_scores = self.lambda_val * torch.matmul(qc, ks.transpose(-2, -1)) / (self.dim_per_head ** 0.5)
        content_attention_scores = torch.matmul(qc, kc.transpose(-2, -1)) / (self.dim_per_head ** 0.5)

        # Concatenate the attention scores
        combined_attention_scores = torch.cat([style_attention_scores, content_attention_scores], dim=-1)
        
        # Apply softmax to get the attention probabilities
        attention_probs = F.softmax(combined_attention_scores, dim=-1)
        
        # Apply dropout to attention probabilities
        attention_probs = self.dropout(attention_probs)

        # Concatenate the values from both content and style along the feature dimension
        combined_values = torch.cat([vs, vc], dim=2)  # Corrected concatenation along the feature dimension

        # Apply the attention probabilities to the combined values
        attention_output = torch.matmul(attention_probs, combined_values)

        # Combine heads
        def combine_heads(x):
            return x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.num_heads * self.dim_per_head)

        # Combine heads to get the final output
        output = combine_heads(attention_output)

        return output
    
class SkipTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None,return_intermediate=False):
        super().__init__()
        self.d_model = encoder_layer.d_model

        self.num_layers = num_layers
        self.norm = norm

        assert num_layers % 2 == 1

        num_block = (num_layers-1)//2

        self.input_blocks = _get_clones(encoder_layer, num_block)
        self.middle_block = _get_clone(encoder_layer)
        self.output_blocks = _get_clones(encoder_layer, num_block)

        self.linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)
        self.return_intermediate = return_intermediate
        self._reset_parameters()
        self.alpha = 1.0

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                control: Optional[Tensor] = None):
        x = src

        xs = []
        intermediate = []
        for i, module in enumerate(self.input_blocks):
            x = module(x, src_mask=mask,src_key_padding_mask=src_key_padding_mask, pos=pos)
            
            if control is not None:
                x = x + self.alpha * control[i]

            xs.append(x)
            intermediate.append(x)

        x = self.middle_block(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        
        # intermediate.append(x)
        # if control is not None:
        #         x = x + self.alpha * control[-1]

        size = len(self.output_blocks)
        for i, (module, linear) in enumerate(zip(self.output_blocks, self.linear_blocks)):
            x = torch.cat([x, xs.pop()], dim=-1)  # xs should have been populated before this loop
            x = linear(x)

            # if control is not None:
            #     x = x + self.alpha * control[size-2-i]

            x = module(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)

        if self.norm is not None:
            x = self.norm(x)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return x
class TransformerEncoderLayertemporal(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        
        # Temporal attention weights
        self.temporal_attn = nn.Linear(d_model, d_model)
        
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def add_temporal_attention(self, src: Tensor):
        # Temporal attention mechanism
        temporal_weights = torch.softmax(self.temporal_attn(src), dim=-1)
        return src * temporal_weights

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        # Add temporal attention
        src = self.add_temporal_attention(src)

        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        # Add temporal attention
        src = self.add_temporal_attention(src)

        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)        
class TwoStreamSkipTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None,return_intermediate=False):
        super().__init__()
        self.d_model = encoder_layer.d_model

        self.num_layers = num_layers
        self.norm = norm

        assert num_layers % 2 == 1

        num_block = (num_layers-1)//2

        self.input_blocks = _get_clones(encoder_layer, num_block)
        self.middle_block = _get_clone(encoder_layer)
        self.output_blocks = _get_clones(encoder_layer, num_block)
        self.style_input_blocks = _get_clones(encoder_layer, num_block)
        # self.style_middle_block = _get_clone(encoder_layer)
        # self.style_output_blocks = _get_clones(encoder_layer, num_block)
        self.linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)
        # self.style_linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)    
        self._reset_parameters()
        self.zero_convs_enc = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        self.zero_convs_enc_s = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        # self.conv_s = (nn.ModuleList([nn.Conv1d(6, 3, 1, padding=0) for _ in range(num_block)]))
        # self.conv_c = (nn.ModuleList([nn.Conv1d(3, 3, 1, padding=0) for _ in range(num_block)]))
        # self.zero_convs_dec = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        # self.zero_convs_dec_s = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        # self.zero_convs_m = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(1)]))
        # self.zero_convs_ms = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(1)]))
        self.alpha = 1.0
        self.bata = 0.5

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, style_src,
                mask: Optional[Tensor] = None, style_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None, style_src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None, style_pos: Optional[Tensor] = None):
        x = src
        x_s = style_src
        hs_base = []
        hs_ctr = []            
        # for module_base, module_ctr, zero, zero_s, conv_c, conv_s in zip(self.input_blocks, self.style_input_blocks, self.zero_convs_enc, self.zero_convs_enc_s, self.conv_c, self.conv_s):        
        for module_base, module_ctr, zero, zero_s in zip(self.input_blocks, self.style_input_blocks, self.zero_convs_enc, self.zero_convs_enc_s):        
            x = module_base(x, src_mask=mask,src_key_padding_mask=src_key_padding_mask, pos=pos)
            x_s = module_ctr(x_s, src_mask=style_mask,src_key_padding_mask=style_src_key_padding_mask, pos=style_pos)
            # x = x + self.alpha * conv_c(zero_s(x_s).permute(1,0,2)).permute(1,0,2)        
            x = x + self.alpha * zero_s(x_s)          
            hs_base.append(x)
            hs_ctr.append(x_s)                                  
            x_s = x_s + zero(x) * self.alpha         
            # x_s = conv_s(torch.cat([x_s, zero(x) * self.bata], dim=0).permute(1,0,2)).permute(1,0,2)           
        x = self.middle_block(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        # x_s = self.style_middle_block(x_s, src_mask=style_mask, src_key_padding_mask=style_src_key_padding_mask, pos=style_pos)
        # x = x + self.alpha * self.zero_convs_ms[0](x_s)
        # x_s = x_s + self.zero_convs_m[0](x) * self.alpha  
        # x = x + self.alpha * self.zero_convs_enc[0](x_s)
        # x_s = x_s + self.zero_convs_enc_s[0](x) * self.bata                 
        size = len(self.output_blocks)
        # for module_base, module_ctr, zero, zero_s, linear, linear_s in zip(self.output_blocks, self.style_output_blocks, self.zero_convs_enc, self.zero_convs_enc_s, self.linear_blocks, self.style_linear_blocks):        
        # for module_base, module_ctr, zero, zero_s, linear, linear_s in zip(self.output_blocks, self.style_output_blocks, self.zero_convs_dec, self.zero_convs_dec_s, self.linear_blocks, self.style_linear_blocks):        
        #     x = torch.cat([x, hs_base.pop()], dim=-1)  # xs should have been populated before this loop
        #     x = linear(x)
        #     x = module_base(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        #     x_s = torch.cat([x_s, hs_ctr.pop()], dim=-1)  # xs should have been populated before this loop
        #     x_s = linear_s(x_s)
        #     x_s = module_ctr(x_s, src_mask=style_mask, src_key_padding_mask=style_src_key_padding_mask, pos=style_pos)
        #     if module_base != self.output_blocks[-1]:                 
        #         x = x + self.alpha * zero_s(x_s)
        #         x_s = x_s + zero(x) * self.alpha         
        #         # x_s = torch.cat([x_s, zero(x) * self.alpha], dim=1)    
        for i, (module, linear) in enumerate(zip(self.output_blocks, self.linear_blocks)):
            x = torch.cat([x, hs_base.pop()], dim=-1)  # xs should have been populated before this loop
            x = linear(x)

            # if control is not None:
            #     x = x + self.alpha * control[size-2-i]

            x = module(x, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)            
        if self.norm is not None:
            x = self.norm(x)
        return x        

class ThreeStreamSkipTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None,return_intermediate=False):
        super().__init__()
        self.d_model = encoder_layer.d_model

        self.num_layers = num_layers
        self.norm = norm

        assert num_layers % 2 == 1

        num_block = (num_layers-1)//2

        self.input_blocks = _get_clones(encoder_layer, num_block)
        self.middle_block = _get_clone(encoder_layer)
        self.output_blocks = _get_clones(encoder_layer, num_block)
        self.style_input_blocks = _get_clones(encoder_layer, num_block)
        self.style_middle_block = _get_clone(encoder_layer)
        self.style_output_blocks = _get_clones(encoder_layer, num_block)
        self.linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)
        self.style_linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)
        self.linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)
        self.style_linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)       
        self._reset_parameters()
        self.zero_convs_enc = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        self.zero_convs_enc_s = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        self.zero_convs_dec = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        self.zero_convs_dec_s = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(num_block)]))
        self.zero_convs_m = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(1)]))
        self.zero_convs_ms = zero_module(nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in range(1)]))    
        self.alpha = 1.0

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, style_src,
                mask: Optional[Tensor] = None, style_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None, style_src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None, style_pos: Optional[Tensor] = None):
        x = src
        x_s = style_src
        hs_base = []
        hs_ctr = [] 
        control_c2s = None
        control_s2c = None
        for module_base, module_ctr, zero, zero_s in zip(self.input_blocks, self.style_input_blocks, self.zero_convs_enc, self.zero_convs_enc_s):        
            x = module_base(x, control_s2c, src_mask=mask,src_key_padding_mask=src_key_padding_mask, pos=pos)
            x_s = module_ctr(x_s, control_c2s, src_mask=style_mask,src_key_padding_mask=style_src_key_padding_mask, pos=style_pos)
            # control_s2c = zero_s(x_s)
            control_s2c = x_s
            hs_base.append(x)
            hs_ctr.append(x_s)                                  
            # control_c2s = zero(x)       
            control_c2s = x      
            # x_s = torch.cat([x_s, zero(x) * self.alpha], dim=1)           
        x = self.middle_block(x, control_s2c, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
        x_s = self.style_middle_block(x_s, control_c2s, src_mask=style_mask, src_key_padding_mask=style_src_key_padding_mask, pos=style_pos)
        # control_s2c = self.zero_convs_ms[0](x_s)
        # control_c2s = self.zero_convs_m[0](x)        
        control_s2c = x_s
        control_c2s = x         
        size = len(self.output_blocks)
        for module_base, module_ctr, zero, zero_s, linear, linear_s in zip(self.output_blocks, self.style_output_blocks, self.zero_convs_dec, self.zero_convs_dec_s, self.linear_blocks, self.style_linear_blocks):        
            x = torch.cat([x, hs_base.pop()], dim=-1)  # xs should have been populated before this loop
            x = linear(x)
            x = module_base(x, control_s2c, src_mask=mask, src_key_padding_mask=src_key_padding_mask, pos=pos)
            x_s = torch.cat([x_s, hs_ctr.pop()], dim=-1)  # xs should have been populated before this loop
            x_s = linear_s(x_s)
            x_s = module_ctr(x_s, control_c2s, src_mask=style_mask, src_key_padding_mask=style_src_key_padding_mask, pos=style_pos)
            if module_base != self.output_blocks[-1]:                 
                # control_s2c = zero_s(x_s)
                # control_c2s = zero(x)      
                control_s2c = x_s
                control_c2s = x                     
                # x_s = torch.cat([x_s, zero(x) * self.alpha], dim=1)                
        if self.norm is not None:
            x = self.norm(x)
        return x        




class SkipAdaINTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None,return_intermediate=False):
        super().__init__()
        self.d_model = encoder_layer.d_model

        self.num_layers = num_layers
        self.norm = norm

        assert num_layers % 2 == 1

        num_block = (num_layers-1)//2
        self.input_blocks = _get_clones(encoder_layer, num_block)
        self.middle_block = _get_clone(encoder_layer)
        self.output_blocks = _get_clones(encoder_layer, num_block)

        self.linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)
        self.return_intermediate = return_intermediate
        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                control: Optional[Tensor] = None,
                style: Optional[Tensor] = None,
                ):
        
        #where to add the control signal need to explore!
        x = src
        xs = []

        intermediate = []
        for i, module in enumerate(self.input_blocks):
            x = module(x, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos,style=style)
            
            if control is not None:
                x = x + control[i]

            xs.append(x)
            intermediate.append(x)

        x = self.middle_block(x, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)

        for (module, linear) in zip(self.output_blocks, self.linear_blocks):
            x = torch.cat([x, xs.pop()], dim=-1)
            x = linear(x)
            x = module(x, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)

        if self.norm is not None:
            x = self.norm(x)
        
        if self.return_intermediate:
            return torch.stack(intermediate)
            
        return x
    
class SkipTransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm=None):
        super().__init__()
        self.d_model = decoder_layer.d_model
        
        self.num_layers = num_layers
        self.norm = norm

        assert num_layers % 2 == 1

        num_block = (num_layers-1)//2
        self.input_blocks = _get_clones(decoder_layer, num_block)
        self.middle_block = _get_clone(decoder_layer)
        self.output_blocks = _get_clones(decoder_layer, num_block)
        self.linear_blocks = _get_clones(nn.Linear(2*self.d_model, self.d_model), num_block)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        x = tgt

        xs = []
        for module in self.input_blocks:
            x = module(x, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            xs.append(x)

        x = self.middle_block(x, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)

        for (module, linear) in zip(self.output_blocks, self.linear_blocks):
            x = torch.cat([x, xs.pop()], dim=-1)
            x = linear(x)
            x = module(x, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)

        if self.norm is not None:
            x = self.norm(x)

        return x

class Transformer(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_encoder_layers=6,
                 num_decoder_layers=6, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False,
                 return_intermediate_dec=False):
        super().__init__()

        encoder_layer = TransformerEncoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        encoder_norm = nn.LayerNorm(d_model) if normalize_before else None
        self.encoder = TransformerEncoder(encoder_layer, num_encoder_layers, encoder_norm)

        decoder_layer = TransformerDecoderLayer(d_model, nhead, dim_feedforward,
                                                dropout, activation, normalize_before)
        decoder_norm = nn.LayerNorm(d_model)
        self.decoder = TransformerDecoder(decoder_layer, num_decoder_layers, decoder_norm,
                                          return_intermediate=return_intermediate_dec)

        self._reset_parameters()

        self.d_model = d_model
        self.nhead = nhead

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, src, mask, query_embed, pos_embed):
        # flatten NxCxHxW to HWxNxC
        bs, c, h, w = src.shape
        src = src.flatten(2).permute(2, 0, 1)
        pos_embed = pos_embed.flatten(2).permute(2, 0, 1)
        query_embed = query_embed.unsqueeze(1).repeat(1, bs, 1)
        mask = mask.flatten(1)

        tgt = torch.zeros_like(query_embed)
        memory = self.encoder(src, src_key_padding_mask=mask, pos=pos_embed)
        hs = self.decoder(tgt, memory, memory_key_padding_mask=mask,
                          pos=pos_embed, query_pos=query_embed)
        return hs.transpose(1, 2), memory.permute(1, 2, 0).view(bs, c, h, w)


class TransformerEncoder(nn.Module):

    def __init__(self, encoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, src,
                mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                control: Optional[Tensor] = None,
                is_intermediate: Optional[bool] = False
                ):
        
        output = src
        intermediate = []

        for i, layer in enumerate(self.layers):
            output = layer(output, src_mask=mask,
                           src_key_padding_mask=src_key_padding_mask, pos=pos)

            if control is not None:
                output = output + control[i]
            
            if self.return_intermediate or is_intermediate:
                intermediate.append(output)
                
        if self.norm is not None:
            output = self.norm(output)

        if self.return_intermediate or is_intermediate:
            return output, torch.stack(intermediate)
        
        return output


class TransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, norm=None, return_intermediate=False):
        super().__init__()
        self.layers = _get_clones(decoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        self.return_intermediate = return_intermediate

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        output = tgt

        intermediate = []

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask,
                           memory_mask=memory_mask,
                           tgt_key_padding_mask=tgt_key_padding_mask,
                           memory_key_padding_mask=memory_key_padding_mask,
                           pos=pos, query_pos=query_pos)
            if self.return_intermediate:
                intermediate.append(self.norm(output))

        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate.pop()
                intermediate.append(output)

        if self.return_intermediate:
            return torch.stack(intermediate)

        return output.unsqueeze(0)


class TransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        
        #src [seqLen,bathsize,feat:256]
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)
        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]


        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)

class CATransformerEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.attn_temp_style = CrossAttention(
                query_dim=d_model,
                heads=nhead,
                dim_head=d_model,
                dropout=dropout,
                bias=False,
                upcast_attention=False,
        )        
        self.norm_temp = nn.LayerNorm(d_model)
        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src, style,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        
        #src [seqLen,bathsize,feat:256]
        src = src.permute(1,0,2).contiguous()
        if style is not None:
            src = self.attn_temp_style(src, style)
        src = src.permute(1,0,2).contiguous()
        src = self.norm_temp(src)

        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)


        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]


        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src, style, 
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)
class TransformerEncoderTemporalLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm_temp = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self.attn_temp = CrossAttention(
                query_dim=d_model,
                heads=nhead,
                dim_head=d_model,
                dropout=dropout,
                bias=False,
                upcast_attention=False,
            )

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None):
        
        #src [seqLen,bathsize,feat:256]
        q = k = self.with_pos_embed(src, pos)
        src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src = self.norm1(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)


        # Temporal-Attention
        src2 = src.permute(1,0,2).contiguous()
        src2 = self.attn_temp(src2) + src2
        src2 = src2.permute(1,0,2).contiguous()
        src = self.norm_temp(src2)

        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]


        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)
        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(src, src_mask, src_key_padding_mask, pos)
        return self.forward_post(src, src_mask, src_key_padding_mask, pos)


class TransformerAdaINEncoderLayer(nn.Module):

    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.d_model = d_model
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.self_attn_s = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # self.linear_s = nn.Linear(d_model, d_model)
        # self.self_attn_a = BlendedAttention(d_model,d_model, nhead,dropout_rate=dropout)
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        self.dropout4 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

        self.adain = AdaInNorm(d_model,d_model)
        # self.atn = nn.MultiheadAttention(d_model, 1, dropout=dropout)
        self.adain_before = False

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self,
                     src,
                     src_mask: Optional[Tensor] = None,
                     src_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     style: Optional[Tensor] = None):
        
        #src [seqLen,bathsize,feat:256]
        if style is not None:
            # seqLen,bathsize,feat = src.shape
            # style = style.unsqueeze(0).expand(seqLen, bathsize, -1)

            q = k = self.with_pos_embed(src, pos)
            src_c = self.self_attn(q, k, value=src, attn_mask=src_mask,
                                    key_padding_mask=src_key_padding_mask)[0]

            # ks = self.with_pos_embed(style, pos)
            src_s = self.self_attn_s(src_c, style, value=style, attn_mask=src_mask,
                                    key_padding_mask=src_key_padding_mask)[0]
    
            src2 = src_c + self.dropout4(src_s)

            # src2 = self.self_attn_a(src,style,pos)
        else:
            q = k = self.with_pos_embed(src, pos)
            src2 = self.self_attn(q, k, value=src, attn_mask=src_mask,
                                    key_padding_mask=src_key_padding_mask)[0]

        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # if style is not None:
        #     src2 = self.adain(style, src)
        #     src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        #     src = src + self.dropout2(src2)
        # else:

        #     src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        #     src = src + self.dropout2(src2)
        #     src = self.norm2(src)

        src2 = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = src + self.dropout2(src2)
        src = self.norm2(src)

        return src

    def forward_pre(self, src,
                    src_mask: Optional[Tensor] = None,
                    src_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    style: Optional[Tensor] = None):
        src2 = self.norm1(src)
        q = k = self.with_pos_embed(src2, pos)
        src2 = self.self_attn(q, k, value=src2, attn_mask=src_mask,
                              key_padding_mask=src_key_padding_mask)[0]
        src = src + self.dropout1(src2)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)

        return src

    def forward(self, src,
                src_mask: Optional[Tensor] = None,
                src_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                style: Optional[Tensor] = None,
                ):

        # if self.adain_before == True and style is not None:
        #     src = self.adain(style, src)

        if self.normalize_before:
            src = self.forward_pre(src, src_mask, src_key_padding_mask, pos,style)
        else:
            src = self.forward_post(src, src_mask, src_key_padding_mask, pos,style)

        # if self.adain_before == False and style is not None:
        #     src = self.adain(style, src)

        return src
        

class AdaInNorm(nn.Module):
    def __init__(self, style_dims, content_dim):
        super(AdaInNorm, self).__init__()
        # style_dims and content_dim should be set here, not reset inside the init
        self.affine2 = nn.Linear(style_dims, style_dims)
        self.affine4 = nn.Linear(style_dims, content_dim * 2)
        self.act = nn.ELU()
        self.norm = nn.LayerNorm(content_dim)  # LayerNorm is fine for [seq_len, batch_size, feat]
        self.dropout = nn.Dropout(0.1)

    def forward(self, s, d):
        # s: [batch_size, feat]
        # d: [seq_len, batch_size, feat]
        s = self.affine2(s)
        s = self.act(s)
        s = self.dropout(s)
        s = self.affine4(s)

        # Split the style features into gamma and beta for each feature
        gamma, beta = torch.chunk(s, chunks=2, dim=1)
        # Reshape gamma and beta to match the shape of content features d
        gamma = gamma.unsqueeze(1).expand(-1, d.size(0), -1)  # [batch_size, seq_len, feat]
        beta = beta.unsqueeze(1).expand(-1, d.size(0), -1)    # [batch_size, seq_len, feat]

        # Apply LayerNorm to content features
        d = self.norm(d)

        # Since LayerNorm is applied, we should permute d to bring batch_size to the first dimension
        # to add gamma and beta correctly
        d = d.permute(1, 0, 2)  # [batch_size, seq_len, feat]

        # Apply AdaIN by using the gamma and beta
        d = (1 + gamma) * d + beta

        # Permute back to match the expected output shape [seq_len, batch_size, feat]
        d = d.permute(1, 0, 2)

        return d


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1,
                 activation="relu", normalize_before=False):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # Implementation of Feedforward model
        self.d_model = d_model
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = _get_activation_fn(activation)
        self.normalize_before = normalize_before

    def with_pos_embed(self, tensor, pos: Optional[Tensor]):
        return tensor if pos is None else tensor + pos

    def forward_post(self, tgt, memory,
                     tgt_mask: Optional[Tensor] = None,
                     memory_mask: Optional[Tensor] = None,
                     tgt_key_padding_mask: Optional[Tensor] = None,
                     memory_key_padding_mask: Optional[Tensor] = None,
                     pos: Optional[Tensor] = None,
                     query_pos: Optional[Tensor] = None):
                     
        q = k = self.with_pos_embed(tgt, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward_pre(self, tgt, memory,
                    tgt_mask: Optional[Tensor] = None,
                    memory_mask: Optional[Tensor] = None,
                    tgt_key_padding_mask: Optional[Tensor] = None,
                    memory_key_padding_mask: Optional[Tensor] = None,
                    pos: Optional[Tensor] = None,
                    query_pos: Optional[Tensor] = None):
        tgt2 = self.norm1(tgt)
        q = k = self.with_pos_embed(tgt2, query_pos)
        tgt2 = self.self_attn(q, k, value=tgt2, attn_mask=tgt_mask,
                              key_padding_mask=tgt_key_padding_mask)[0]
        tgt = tgt + self.dropout1(tgt2)
        tgt2 = self.norm2(tgt)
        tgt2 = self.multihead_attn(query=self.with_pos_embed(tgt2, query_pos),
                                   key=self.with_pos_embed(memory, pos),
                                   value=memory, attn_mask=memory_mask,
                                   key_padding_mask=memory_key_padding_mask)[0]
        tgt = tgt + self.dropout2(tgt2)
        tgt2 = self.norm3(tgt)
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt2))))
        tgt = tgt + self.dropout3(tgt2)
        return tgt

    def forward(self, tgt, memory,
                tgt_mask: Optional[Tensor] = None,
                memory_mask: Optional[Tensor] = None,
                tgt_key_padding_mask: Optional[Tensor] = None,
                memory_key_padding_mask: Optional[Tensor] = None,
                pos: Optional[Tensor] = None,
                query_pos: Optional[Tensor] = None):
        if self.normalize_before:
            return self.forward_pre(tgt, memory, tgt_mask, memory_mask,
                                    tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)
        return self.forward_post(tgt, memory, tgt_mask, memory_mask,
                                 tgt_key_padding_mask, memory_key_padding_mask, pos, query_pos)


def _get_clone(module):
    return copy.deepcopy(module)

def _get_clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for i in range(N)])


def build_transformer(args):
    return Transformer(
        d_model=args.hidden_dim,
        dropout=args.dropout,
        nhead=args.nheads,
        dim_feedforward=args.dim_feedforward,
        num_encoder_layers=args.enc_layers,
        num_decoder_layers=args.dec_layers,
        normalize_before=args.pre_norm,
        return_intermediate_dec=True,
    )


def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
