#!/usr/bin/env python3
"""
Basic embedding blocks

author: jy
"""
import torch
import torch.nn as nn



class Base(nn.Module):
    """
    Basic embedding layer
    """
    def __init__(self,
                 n_embed:int = None,
                 n_dim:int = None,
                 padding_idx:int = -1,
                 dtype = torch.float32,
                 **kwargs
                 ):
        super(Base, self).__init__()
        self.embedding_layer = nn.Embedding(
            num_embeddings = n_embed,
            embedding_dim = n_dim,
            padding_idx = padding_idx,
            dtype = dtype
        )

    def forward(self, x,):
        return self.embedding_layer(x)


class Val_Embedding(nn.Module):
    """
    Embedding for modality values beside tokens
    """
    def __init__(self,
                 n_bins:int = 15,
                 n_modalities:int = None,
                 embed_dim:int = None,
                 padding_idx:int = None,
                 dtype = torch.float32,
                 **kwargs
                 ):
        super(Val_Embedding, self).__init__()
        self.applying_mod = range(n_modalities)
        # Set value embedding layers for each modality
        for i in self.applying_mod:
            setattr(self, f"mod_{i}", Base(
                n_embed = n_bins,
                n_dim = embed_dim,
                padding_idx = padding_idx,
                dtype = dtype
            ))

    def forward(self, x,):
        result = None
        # Get modality embeddings
        for i, mod in enumerate(self.applying_mod):
            layer = getattr(self, f"mod_{mod}")
            if result is None:
                result = layer(x[:, i, :].long())
            else:
                result += layer(x[:, i, :].long())
        return result



class SGT_Embedding(nn.Module):
    """
    Single Gene Token Embedding
    All samples within the same batch must have the same tokens
    so must be same species
    """
    def __init__(self,
                 n_token:int = 4000,
                 embed_dim:int = None,
                 padding_idx:int = None,
                 dtype = torch.float32,
                 **kwargs
                 ):
        super(SGT_Embedding, self).__init__()
        self.pad = padding_idx

        # Set the embedding layer
        self.embed_layer = Base(
            n_embed = n_token,
            n_dim = embed_dim,
            padding_idx = self.pad,
            dtype = dtype
        )

    def forward(self, tokens, nbatch:int = 2,):
        return self.embed_layer(
            tokens.long().unsqueeze(0).expand(nbatch, -1)
        )
    