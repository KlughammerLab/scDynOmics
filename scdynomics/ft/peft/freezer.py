#!/usr/bin/env python3
"""
Basic module to freeze the base model for fine-tuning

author: jy
"""
import math
import torch.nn as nn
import pytorch_lightning as pl



class Freezer(pl.LightningModule):
    """
    Only freeze the base model
    """
    def __init__(self,
                 base_model = None,
                 lora_mode:str = "frozen",
                 ):
        super().__init__()
        self.save_hyperparameters(ignore=["base_model"])
        self.base_model = base_model
        self.lora_mode = lora_mode.lower()
        assert self.lora_mode in ["frozen", "hot",], \
            f"lora_mode {self.lora_mode} not supported"
        if lora_mode != "hot":
            self.unfreeze_base_model(mode=False)
        else:
            self.unfreeze_base_model(mode=True)
        
        # Update the hparams
        self.hparams.update(**base_model.hparams)

    def unfreeze_base_model(self, mode: bool = False):
        """
        Unfreeze the base model
        """
        for param in self.base_model.parameters():
            param.requires_grad = mode
    
    def _init_weights(self, module):
        """
        Kaiming Uniform + Zero initialization for LoRA layers
        """
        if isinstance(module, nn.Linear):
            # Up-Projection (latent -> embed)
            if module.in_features == self.hparams.latent_dim:
                nn.init.zeros_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            # Down-Projection (embed -> latent)
            elif module.in_features == self.hparams.embed_dim:
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                    
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.weight is not None:
                nn.init.ones_(module.weight)
                    
           