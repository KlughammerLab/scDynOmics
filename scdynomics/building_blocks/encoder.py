#!/usr/bin/env python3
"""
Basic Transformer encoder blocks

author: jy
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from ._xformers import MultiHeadDispatch, build_attention
from ._helper import FeedForward, layer_drop
from.linear_attn import LinformerAttention



class Block(nn.Module):
    """
    A single transformer encoder block.
    """
    def __init__(self,
                 attention:str = "scaled_dot_product", # "linformer",
                 pre_norm:bool = True,

                 input_dim:int = None,
                 output_dim:int = None,
                 attn_dropout: float = 0.0,

                 dim_key:int = None,
                 dim_value:int = None,
                 seq_len:int = None,
                 projection_len:int = None,
                 proj_tf:bool = False,
                 one_kv_head:bool = False,
                 share_kv:bool = True,
                 n_tf:int = None,

                 num_heads:int = 1,
                 dim_feedforward:int = 512,
                 dropout_prob:float = 0.05,
                 causal: bool = False,
                 use_rotary_embeddings:bool = False,
                 bias:bool = True,
                 glu:bool = False,
                 layer_norm_eps:float = 1e-5,
                 **kwargs
                 ):
        super(Block, self).__init__()
        self.attention = attention
        self.pre_norm = pre_norm

        self.input_dim = input_dim
        self.output_dim = output_dim
    
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.dim_feedforward = dim_feedforward
        self.dropout_prob = dropout_prob

        # Multi Head Attention layer
        if attention == "scaled_dot_product":
            self.multi_head_att = nn.MultiheadAttention(
                embed_dim=self.input_dim,
                num_heads=self.num_heads,
                dropout=attn_dropout,
                batch_first=True,
                bias=bias,
            )
        elif attention == "linformer":
            self.multi_head_att = LinformerAttention(
                dim = self.input_dim,
                seq_len = seq_len,
                heads = self.num_heads,
                proj_dim = projection_len,
                proj_tf = proj_tf,
                one_kv_head = one_kv_head,
                share_kv = share_kv,
                n_tf = n_tf,
                dropout = attn_dropout
            )

        self.dropout = nn.Dropout(self.dropout_prob)
        self.norm1 = nn.LayerNorm(
            self.input_dim,
            eps=layer_norm_eps,
            bias=bias
        )
        # Two-layer Feed Forward MLP
        self.ffw = FeedForward(
            in_dim = self.input_dim,
            latent_dim = self.dim_feedforward,
            bias=bias,
            dropout = self.dropout_prob,
            activation = nn.GELU,
            glu = glu
        )
        self.norm2 = nn.LayerNorm(
            self.output_dim,
            eps=layer_norm_eps,
            bias=bias
        )

    def forward(self,
                q,
                k=None,
                v=None,
                att_mask=None,
                key_padding_mask=None,
                need_weights:bool=True,
                **kwargs
                ):
        
        # Attention Part 
        residual_attn = q 
        # Apply pre-norm to create the inputs for the attention mechanism
        x_q = self.norm1(q) if self.pre_norm else q
        x_k = x_q if k is None else (self.norm1(k) if self.pre_norm else k)
        x_v = x_q if v is None else (self.norm1(v) if self.pre_norm else v)
        attn_out, attn_weights = self.multi_head_att(
            x_q, x_k, x_v,
            attn_mask=att_mask,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
        )
        attn_out = self.dropout(attn_out) 

        x = residual_attn + attn_out 
        # Apply standard post-norm if pre-norm is disabled
        x = x if self.pre_norm else self.norm1(x)

        # Feedforward Part
        residual_ffw = x
        # Apply pre-norm for the feedforward network
        x_norm = self.norm2(x) if self.pre_norm else x
        ffw_out = self.ffw(x_norm)  
        ffw_out = self.dropout(ffw_out) 
        x = residual_ffw + ffw_out 
        # Apply standard post-norm if pre-norm is disabled
        x = x if self.pre_norm else self.norm2(x)
        
        return x
    
 

class Encoder(pl.LightningModule):
    """
    A simple multi layer encoder module
    """
    def __init__(self,
                 attention:str = "scaled_dot_product",
                 pre_norm:bool = True,
                 
                 input_dim:int = None,
                 output_dim:int = None,
                 attn_dropout: float = 0.0,

                 dim_key:int = None,
                 dim_value:int = None,
                 seq_len:int = None,
                 projection_len:int = None,
                 switch_tf_proj_layer:list = None,
                 one_kv_head:bool = True,
                 share_kv:bool = True,
                 n_tf:int = None,

                 num_heads:int = 1,
                 dim_feedforward:int = 512,
                 dropout_prob:float = 0.0,
                 causal: bool = False,
                 bias:bool = True,
                 glu:bool = False,
                 layer_norm_eps:float = 1e-5,
                 use_rotary_embeddings:bool = False,
                 num_layers:int = 1,
                 
                 **kwargs
                 ):
        super().__init__()
        self._explaining = False
        self.output_dim = output_dim if output_dim is not None else input_dim

        self.model = list()
        if switch_tf_proj_layer is None:
            switch_tf_proj_layer = [False]
        assert num_layers % len(switch_tf_proj_layer) == 0, \
            "num_layers should be divisible by the number of switch_tf_proj_layer"
        for i in range(num_layers // len(switch_tf_proj_layer)):
            for j, proj_tf in enumerate(switch_tf_proj_layer):
                self.model.append(
                    Block(
                        attention = attention,
                        pre_norm = pre_norm,

                        input_dim = input_dim,
                        output_dim = self.output_dim,
                        attn_dropout = attn_dropout,

                        dim_key = dim_key,
                        dim_value = dim_value,
                        seq_len = seq_len,
                        projection_len = projection_len,
                        proj_tf = proj_tf,
                        one_kv_head = one_kv_head,
                        share_kv = share_kv,
                        n_tf = n_tf,
                        
                        num_heads = num_heads,
                        dim_feedforward = dim_feedforward,
                        dropout_prob = dropout_prob,
                        causal = causal,
                        bias = bias,
                        glu = glu,
                        layer_norm_eps = layer_norm_eps,
                        use_rotary_embeddings = use_rotary_embeddings,
                    ) 
                )
        self.model = nn.ModuleList(self.model)
        
    def forward(self,
                x,
                att_mask=None,
                key_padding_mask=None,
                **kwargs
                ):
        """
        We would not need att_mask much
        But we will need key_padding_mask while tokenizing
        """
        for i, layer in enumerate(self.model):
            x = layer(
                x,
                att_mask=att_mask,
                key_padding_mask=key_padding_mask,
                **kwargs
            )

        return x