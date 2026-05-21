#!/usr/bin/env python3
"""
Some helper functions and classes

author: jy
"""
import math
import torch
import torch.nn as nn



def xavier_uniform_init_(tensor):
    """
    Initializes the given tensor using Xavier (Glorot) uniform initialization.
    The range of the uniform distribution is [-1/sqrt(dim), 1/sqrt(dim)],
    where dim is the size of the last dimension of the tensor.
    
    Args:
        tensor (torch.Tensor): A PyTorch tensor to be initialized.

    Returns:
        torch.Tensor: The initialized tensor.
    """
    dim = tensor.shape[-1]
    std = 1 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor



def layer_drop(layers, prob):
    """
    Randomly drop layers with a given probability.
    At least one layer is always kept.
    """
    to_drop = torch.empty(len(layers)).uniform_(0, 1) < prob
    blocks = [block for block, drop in zip(layers, to_drop) if not drop]
    blocks = layers[:1] if len(blocks) == 0 else blocks
    return blocks



class FeedForward(nn.Module):
    """
    FeedForward module for a transformer-like architecture.
    
    Args:
        in_dim (int): Input dimension.
        latent_dim (int, optional): Latent dimension (default: 1024).
        dropout (float, optional): Dropout rate (default: 0.).
        bias (bool, optional): Whether to use bias in linear layers (default: True).
        activation (callable, optional): Custom activation function (default: GELU).
        glu (bool, optional): Whether to use Gated Linear Units (GLU) (default: False).
    """
    def __init__(self,
                 in_dim:int,
                 latent_dim:int = 1024,
                 bias:bool = True,
                 dropout:float = 0.0,
                 activation = nn.GELU,
                 glu:bool = False,
                 ):
        super().__init__()
        self.act = activation()
        self.glu = glu  # Whether to use Gated Linear Units

        # First linear layer:
        # If GLU is enabled, output dimension is doubled (for gating mechanism)
        self.w1 = nn.Linear(
            in_dim,
            latent_dim * (2 if glu else 1),
            bias=bias
        )

        # Dropout layer for regularization
        self.dropout = nn.Dropout(dropout)

        # Second linear layer: projects back to the original dimension
        self.w2 = nn.Linear(
            latent_dim,
            in_dim,
            bias=bias
        )

    def forward(self, x, **kwargs):
        if not self.glu:
            # Standard feedforward
            x = self.w1(x)
            x = self.act(x)
        else:
            # Gated Linear Unit (GLU) variant:
            # Split the w1 output into two equal parts along the last dimension
            x, v = self.w1(x).chunk(2, dim=-1)
            x = self.act(x) * v  # Element-wise multiplication for gating

        # Apply dropout
        x = self.dropout(x)

        # Project back to original dimension
        x = self.w2(x)

        return x