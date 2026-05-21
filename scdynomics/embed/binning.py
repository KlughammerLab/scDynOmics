#!/usr/bin/env python3
"""
Basic embedding blocks

author: jy
"""
import torch
import torch.nn as nn



class Value_Binning(nn.Module):
    """
    Value binning for continuous variables
    The input is expected to be log1p transformed

    bin 0 is reserved for masking
    bin 1 can be preserved for padding
    """
    def __init__(self,
                 n_reserved:int = 2,
                 max_nbin:int = 20,
                 binning_factor:int = 1,
                 # 1 means each ceiled value is a seperate bin
                 **kwargs
                 ):
        super(Value_Binning, self).__init__()
        self.n_reserved = n_reserved
        self.max_nbin = max_nbin
        self.binning_factor = binning_factor
        

    def forward(self, x,):
        # Warning! Be careful with the grad!
        bin = torch.ceil(
            torch.ceil(x).long() / self.binning_factor
        ) + self.n_reserved
        return torch.where(
            bin >= self.max_nbin,
            torch.tensor(self.max_nbin-1, device=x.device),
            bin
        )
