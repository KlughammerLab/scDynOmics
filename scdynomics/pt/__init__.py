#!/usr/bin/env python3
"""
Pretrainer template

author: jy
"""
import torch
import torch.nn as nn
import pytorch_lightning as pl
from scdynomics.building_blocks import configure_optimizers as config_optim
from .reconstructor import Masked_Pretrainer


class Template(pl.LightningModule):
    """
    Template pretrainer module with input masking and reconstruction.
    """
    def __init__(self, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self._tokens_seen = 0

        """
        Some model components
        """
        # Set the loss function
        self.criterion = None
        self.apply(self._init_weights)
        
    def forward(self, **kwargs):
        return 
    
    def configure_optimizers(self):
        """
        Create the optimizer and the training schedule:
        """
        return config_optim(
            named_parameters = self.named_parameters(),
            **self.hparams
        )
    
    def training_step(self, batch, batch_idx):
        """
        training_step defines the train loop.
        """
        loss = None
        return loss

    def test_step(self, batch, batch_idx):
        return
    
    def validation_step(self, batch, batch_idx):
        return
    
    def _init_weights(self, module):
        """
        Initialize weights for the model.

        WARNING!
        Init embedding layer this way can break padding
        """
        if isinstance(module, (nn.Linear,)): # removed nn.Embedding
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.weight is not None:
                nn.init.ones_(module.weight)
    
    def _make_padding_mask(self, x, n_token):
        """
        Create padding mask for the input
        """
        batch, mod, seq = x.shape
        mask = torch.zeros((batch, seq))
        for i in range(batch):
            start_padding = n_token[i]
            mask[i, start_padding:] += 1
        return mask.bool()

__all__ = [
    "Template",
    "Masked_Pretrainer"
]