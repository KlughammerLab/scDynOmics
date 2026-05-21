#!/usr/bin/env python3
"""
Adapter module for parameter-efficient fine-tuning

author: jy
"""
import torch
import torch.nn as nn
from .freezer import Freezer



class Adapter(Freezer):
    """
    Adapter module
    """
    def __init__(self,
                 base_model = None,
                 lora_mode:str = "frozen",
                 num_layers:int = 1,
                 embed_dim:int = 24,
                 latent_dim:int = 512,
                 lora_dropout:float = 0.0,
                 lora_bias:bool = False,
                 lora_activation:str=None,
                 adapter_dual_connection:bool=False,
                 **kwargs,
                 ) -> None:
        super().__init__(base_model=base_model, lora_mode=lora_mode)
        self.adapter_dual_connection = adapter_dual_connection
        # For Torch based models
        self.attn_adapters = self.make_adapter(self.hparams.num_layers)
        self.ffw_adapters = self.make_adapter(self.hparams.num_layers)

        # Set the model
        self.attn_adapters.apply(self._init_weights)
        self.ffw_adapters.apply(self._init_weights)
    
    def make_adapter(self, n_adapters) -> nn.ModuleList:
        """
        Make adapter layers
        """
        adapters = list()
        for _ in range(n_adapters):
            # Encoding layer
            adapter = [nn.Linear(
                self.hparams.embed_dim,
                self.hparams.latent_dim,
                bias=self.hparams.lora_bias,
            )]
            # Activation
            activation = self.hparams.lora_activation
            if activation is not None:
                if activation.lower() == 'relu':
                    adapter.append(nn.ReLU())
                elif activation.lower() == 'gelu':
                    adapter.append(nn.GELU())
                else:
                    raise ValueError(f"Activation {activation} not supported")
            # Dropout layer
            adapter.append(nn.Dropout(self.hparams.lora_dropout))
            # Decoding layer
            adapter.append(
                nn.Linear(
                    self.hparams.latent_dim,
                    self.hparams.embed_dim,
                    bias=self.hparams.lora_bias,
                )
            )
            # Combine
            adapters.append(nn.Sequential(*adapter))
        return nn.ModuleList(adapters)
        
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

    def _apply_attn(self,
                    layer,
                    x:torch.Tensor,
                    attn_mask:torch.Tensor=None,
                    key_padding_mask:torch.Tensor=None,
                    ) -> torch.Tensor:
        """
        Apply attention layer to the input
        The post-attention norm is not included
        """
        x1 = layer.norm1(x) if layer.pre_norm else x.clone()
        x1 = layer.multi_head_att(
            x1, x1, x1,
            attn_mask = attn_mask,
            key_padding_mask = key_padding_mask,
            need_weights = False,
        )
        x1 = layer.dropout(x1)
        return x1

    def _apply_ffn(self,
                   layer,
                   x:torch.Tensor,
                   ) -> torch.Tensor:
        """
        Apply feedforward layer to the input
        The post-attn norm is included here
        but the post-ffn norm is not included
        """
        x1 = x if layer.pre_norm else layer.norm1(x)
        x1 = layer.norm2(x1) if layer.pre_norm else x1.clone()
        return layer.dropout(layer.ffw(x1))

    def _apply_adapter(self,
                       adapter:nn.Module,
                       x:torch.Tensor,
                       x1:torch.Tensor,
                       ) -> torch.Tensor:
        """
        Apply adapter to the input
        """
        if self.adapter_dual_connection:
            return adapter(x1) + x1 + x
        else:
            return adapter(x1) + x
