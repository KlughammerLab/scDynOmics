#!/usr/bin/env python3
"""
Basic embedding blocks

author: jy
"""
import torch
import torch.nn as nn
from scdynomics.embed.embedding import SGT_Embedding, Val_Embedding
from scdynomics.embed.binning import Value_Binning



class Genome_Embedder(nn.Module):
    """
    Coembedding multimodal data for genome-wide models.
    Since the input has fixed order,
    using abosult position embeddings + value binning -> value embedding
    """
    def __init__(self,
                 n_tokens:int = 4000,
                 n_bins:int = 15,
                 n_modalities:int = 2,
                 embed_dim:int = 1,
                 padding_idx:int = None,
                 dtype = torch.float32,
                 **kwargs
                 ):
        super(Genome_Embedder, self).__init__()
        self.n_tokens = n_tokens
        self.n_mod = n_modalities

        # Set absolute position embedding layer
        self.sgt_emb = SGT_Embedding(
            n_token = n_tokens,
            embed_dim = embed_dim,
            padding_idx = padding_idx,
            dtype = dtype
        )

        # Set value embedding layers
        self.val_emb = Val_Embedding(
            n_bins = n_bins,
            n_modalities = n_modalities,
            embed_dim = embed_dim,
            padding_idx = padding_idx,
            dtype = dtype
        )

    def forward(self, x, tokens = None):
        return self.sgt_emb(tokens.to(x.device), x.shape[0]) + self.val_emb(x)



class Concat_Embedder(nn.Module):
    """
    Concatenate multimodal data for genome-wide models.
    TBTested
    """
    def __init__(self,
                 n_tokens:int = 4000,
                 n_bins:int = 15,
                 n_modalities:int = 2,
                 embed_dim:int = 1,
                 padding_idx:int = None,
                 dtype = torch.float32,
                 **kwargs
                 ):
        super(Concat_Embedder, self).__init__()
        self.n_tokens = n_tokens
        self.n_mod = n_modalities

        # Set absolute position embedding layer
        self.sgt_emb = SGT_Embedding(
            n_token = n_tokens,
            embed_dim = embed_dim,
            padding_idx = padding_idx,
            dtype = dtype
        )

        # Set modality embedding layer
        self.modality_emb = nn.Embedding(
            num_embeddings = n_modalities,
            embedding_dim = embed_dim,
            padding_idx = padding_idx,
            dtype = dtype
        )

        # Set value embedding layers
        self.applying_mod = range(n_modalities)
        # Set value embedding layers for each modality
        for i in self.applying_mod:
            setattr(self, f"mod_{i}", nn.Embedding(
                num_embeddings = n_bins,
                embedding_dim = embed_dim,
                padding_idx = padding_idx,
                dtype = dtype
            ))

    def forward(self, x, tokens = None):
        # get gene embedding
        gene_embeddings = self.sgt_emb(tokens.to(x.device), x.shape[0])

        result = None
        for i, mod in enumerate(self.applying_mod):
            modality_embed = gene_embeddings + self.modality_emb(
                torch.tensor(mod, device = x.device)
            )
            value_embedder = getattr(self, f"mod_{mod}")

            if result is None:
                result = modality_embed + value_embedder(x[:, i, :].long())
            else:
                result = torch.cat(
                    (result, modality_embed + value_embedder(x[:, i, :].long())),
                    dim = -1
                )

        return result

__all__ = [
    "Value_Binning",
    "Genome_Embedder",
    "Concat_Embedder",
]