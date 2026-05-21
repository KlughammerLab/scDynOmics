#!/usr/bin/env python3
"""
Basic Dropout building blocks

author: jy
"""
import torch
import torch.nn as nn



class Input_Dropout(nn.Module):
    """
    Dropout all channels of features selected
    """
    def __init__(self,
                 dropout_prob:float = 0.0,
                 val_zero_bin:float = 0.0,
                 mask_value:float = 0.0,
                 **kwargs):
        """
        Args:
            dropout_prob: probability of dropping out a feature
            val_zero_bin: value of the zero bin, usually 0 + n_reserved_tokens
            mask_value: value of the mask
        """
        super(Input_Dropout, self).__init__()
        self.dropout_prob = dropout_prob
        self.val_zero_bin = val_zero_bin
        self.mask_value = mask_value

    def forward(self, x, return_mask:bool = True):
        batch_size, modality, features = x.shape
        mask = torch.ones_like(x)
        
        for i in range(batch_size):
            non_zero_features = torch.where(
                torch.any(x[i] != self.val_zero_bin, dim=0)
                )[0]
            drop_nfeas = int(non_zero_features.shape[0] * self.dropout_prob)

            # Randomly select non zero features to drop for this batch
            selection = non_zero_features[
                torch.randperm(non_zero_features.shape[0])[:drop_nfeas]
            ]
            mask[i, :, selection] = self.mask_value
        
        ans = torch.where(mask == self.mask_value, self.mask_value, x)
        if return_mask:
            return ans, mask
        else:
            return ans, None
