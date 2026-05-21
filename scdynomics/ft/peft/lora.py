#!/usr/bin/env python3
"""
LoRA based module

author: jy
"""
import torch
import torch.nn as nn
from .adapter import Adapter
# from xformers.triton import FusedLinear



class LoRA(Adapter):
    """
    Simple LoRA Adapter module
    """
    def _apply_adapter(self,
                       adapter:nn.Module,
                       x:torch.Tensor,
                       x1:torch.Tensor,
                       ) -> torch.Tensor:
        """
        Apply adapter to the input
        """
        return adapter(x) + x1
        
    def forward(self,
                x,
                attn_mask=None,
                key_padding_mask=None,
                **kwargs
                ) -> torch.Tensor:
        out = x
        for i,layer in enumerate(self.base_model.model):
            # Attention part
            x1 = self._apply_attn(layer,out,attn_mask,key_padding_mask,)
            # Adapter addition
            x1 = self._apply_adapter(self.attn_adapters[i], out, x1)
            # Feedforward part
            x1 = self._apply_ffn(layer, x1)
            # Adapter addition
            out = self._apply_adapter(self.ffw_adapters[i], out, x1)
            out = out if layer.pre_norm else layer.norm2(out)

        return out
