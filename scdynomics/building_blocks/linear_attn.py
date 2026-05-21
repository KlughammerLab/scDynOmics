#!/usr/bin/env python3
"""
Modules to implement the unmasked linear attention mechanism.

author: jy
"""
import torch
from torch import nn
from torch.nn import functional as F
from ._helper import xavier_uniform_init_



class EfficientAttention(nn.Module):
    """
    Efficient attention mechanism with linear complexity
    Modified from https://github.com/cmsflash/efficient-attention/

    WARNING: 
    The input tensor shapes are not fully compatible with other stuffs yet!
    Using LinformerAttention is recommended for now.

    Citation:
    @inproceedings{shen2021efficient,
        author = {Zhuoran Shen and Mingyuan Zhang and Haiyu Zhao and Shuai Yi and Hongsheng Li},
        title = {Efficient Attention: Attention with Linear Complexities},
        booktitle = {WACV},
        year = {2021},
    }
    """
    def __init__(self,
                 input_dim:int,
                 dim_key:int = None,
                 dim_value:int = None,
                 num_heads:int = 1,
                 ):
        super().__init__()
        self.input_dim = input_dim
        self.k_channels = dim_key if dim_key is not None else input_dim
        self.v_channels = dim_value if dim_value is not None else input_dim
        self.num_heads = num_heads

        assert self.k_channels % num_heads == 0, \
            "Key dim must be divisible by heads"
        assert self.v_channels % num_heads == 0, \
            "Value dim must be divisible by heads"

        self.to_q = nn.Linear(input_dim, self.k_channels)
        self.to_k = nn.Linear(input_dim, self.k_channels)
        self.to_v = nn.Linear(input_dim, self.v_channels)
        self.to_out = nn.Linear(self.v_channels, input_dim)

    def forward(self, q, k=None, v=None, **kwargs):
        k = q if k is None else k
        v = q if v is None else v

        b, n, _ = q.shape
        queries = self.to_q(q)
        keys = self.to_k(k)
        values = self.to_v(v)

        # Shape becomes: (Batch, Heads, Seq_Len, Head_Dim)
        queries = queries.view(b, n, self.num_heads, -1).transpose(1, 2)
        keys = keys.view(b, k.shape[1], self.num_heads, -1).transpose(1, 2)
        values = values.view(b, v.shape[1], self.num_heads, -1).transpose(1, 2)
        queries = F.softmax(queries, dim=-2)
        keys = F.softmax(keys, dim=-2)

        # 1. Global Context: Keys^T @ Values -> (Batch, Heads, Head_k, Head_v)
        context = keys.transpose(-1, -2) @ values
        
        # 2. Attended Values: Queries @ Context -> (Batch, Heads, Seq_Len, Head_v)
        attended = queries @ context

        # Merge heads back together
        attended = attended.transpose(1, 2).contiguous().view(b, n, self.v_channels)
        
        # Reproject and add residual
        out = self.to_out(attended) + q

        return out


class LinformerAttention(nn.Module):
    r"""
    Linear Projection Attention module based on Linformer

    https://github.com/lucidrains/linformer/blob/master/linformer/linformer.py
    """
    def __init__(self,
                 dim:int,
                 seq_len:int,
                 proj_dim:int = None, # the "k" in the paper, not key
                 heads:int = 8,
                 dim_head:int = None,
                 one_kv_head:bool = False,
                 share_kv:bool = False,
                 n_tf:int = None,
                 proj_tf:bool = False,
                 dropout:float = 0.0,
                 **kwargs
                 ):
        super().__init__()
        # Basic parameters
        assert (dim % heads) == 0, 'dimension must be divisible by the number of heads'
        self.seq_len = seq_len
        self.proj_dim = proj_dim
        self.heads = heads
        self.n_tf = n_tf
        self.proj_tf = proj_tf

        # KV related parameters
        dim_head = dim_head if dim_head is not None else dim // heads
        kv_dim = dim_head if one_kv_head else (dim_head * heads)
        self.dim_head = dim_head

        # QK projections
        self.to_q = nn.Linear(dim, dim_head * heads, bias = False)
        self.to_k = nn.Linear(dim, kv_dim, bias = False)
        self.to_v=nn.Linear(dim, kv_dim, bias=False) if not share_kv else None

        # Linear projections for keys and values
        self.proj_k = None
        self.proj_v = None
        if proj_dim is not None:
            # Determine the linear projection dimensions
            if not proj_tf:
                proj_init = torch.zeros(seq_len, proj_dim)
            else:
                proj_init = torch.zeros(n_tf, proj_dim)

                self.register_buffer(
                    "rand_indices",
                    torch.randperm(seq_len)[:n_tf],
                    persistent=True,
                )

            self.proj_k = nn.Parameter(xavier_uniform_init_(proj_init))

            if not share_kv:
                self.proj_v = nn.Parameter(xavier_uniform_init_(proj_init))
            
        # dropout and to_out
        self.dropout = nn.Dropout(dropout)
        self.to_out = nn.Linear(dim_head * heads, dim)

    def _get_qkv(self, q, k=None, v=None):
        r"""
        Get the query, key, and value tensors
        """
        # Take q as k and v if not provided
        # k and v are expected to be the same
        k = q if k is None else k
        v = q if v is None else v

        # Cutting to TF if needed
        if self.proj_tf:
            k = k[:, self.rand_indices]
            v = v[:, self.rand_indices]

        queries = self.to_q(q)
        keys = self.to_k(k)
        values = self.to_v(v) if self.to_v is not None else keys
        return queries, keys, values
    
    def _get_attn(self, queries, keys,):
        r"""
        Get the attention matrix from queries and keys
        """
        qk_product = torch.einsum(
            'bhnd,bhkd->bhnk',
            queries,
            keys
        )
        dots =  qk_product * (self.dim_head ** -0.5)
        attn = dots.softmax(dim=-1)
        attn = self.dropout(attn)
        return attn

    def _get_output(self,
                    queries, 
                    keys,
                    values,
                    q_shapes,
                    need_weights:bool=True):
        r"""
        Get the output from attention and values
        """
        # get the output
        attn = self._get_attn(queries, keys)
        out = torch.einsum('bhnk,bhkd->bhnd', attn, values)

        # split heads
        b, n, d =  q_shapes
        out = out.transpose(1, 2).reshape(b, n, -1)

        # output projection
        out = self.to_out(out)

        if need_weights:
            return out, attn
        else:
            return out

    def forward(self,
                q,
                k=None,
                v=None,
                need_weights:bool=True,
                **kwargs
                ):
        # get shapes
        b, n, d =  *q.shape,
        # init embedding
        queries, keys, values = self._get_qkv(q, k, v)

        # Project keys and values
        if self.proj_k is not None:
            kv_projs = (
                self.proj_k,
                self.proj_v if self.to_v is not None else self.proj_k
            )

            # allow for variable sequence lengths
            # (less than maximum sequence length) by slicing projections
            if keys.shape[1] < self.seq_len:
                kv_projs = map(lambda t: t[:keys.shape[1]], kv_projs)

            # project keys and values along the sequence length dimension to k
            proj_seq_len = lambda args: torch.einsum('bnd,nk->bkd', *args)
            keys, values = map(proj_seq_len, zip((keys, values), kv_projs))

        # merge head into batch for queries and key / values
        queries = queries.reshape(b, n, self.heads, -1).transpose(1, 2)
        
        proj_dim = self.proj_dim if self.proj_dim is not None else self.n_tf
        if proj_dim is None:
            raise ValueError(
                'Projection dimension is not set, please set it in the config'
            )
        
        merge_key_values = lambda t: t.reshape(
            b, proj_dim, -1, self.dim_head
            ).transpose(1, 2).expand(-1, self.heads, -1, -1)
        keys, values = map(merge_key_values, (keys, values))

        return self._get_output(
            queries,
            keys,
            values,
            (b, n, d),
            need_weights=need_weights
        )