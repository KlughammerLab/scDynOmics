#!/usr/bin/env python3
"""
Normalization modules for scDynOmics

author: jy
"""	
import torch
import numpy as np
import scanpy as sc
import anndata as ad, hdf5plugin
from scipy.sparse import csr_matrix



def l1_normalize(tensor:torch.Tensor):
    """
    L1 normalize a tensor
    Note: Not really for adata but explanation results.
    """
    abs_sum = torch.sum(torch.abs(tensor))
    if abs_sum == 0:
        return tensor
    return tensor / abs_sum

def tpm(adata = None,
        layer:str = None,
        target_sum:float = 1e6,
        ) -> ad.AnnData:
    """
    Calculate TPM from a csr sparse matrix of gene expression data.
    """
    adata = adata.to_memory()
    if layer is None or layer.upper() == 'X':
        mat = adata.X
    elif layer is not None:
        mat = adata.layers[layer]
    else:
        raise ValueError(
            "Layer should be either None, 'X' or a valid layer name."
        )

    # Get gene length array (ib kb)
    starts = adata.var['start'].astype(int).values
    ends = adata.var['end'].astype(int).values
    gene_lengths = np.abs(ends - starts) / 1000.0

    # Calculate RPK
    mat = mat.multiply(1 / gene_lengths)

    # Sum RPK values for each cell (row-wise sum)
    scaling_factor = np.array(mat.sum(axis=1)).flatten()
    scaling_factor[scaling_factor == 0] = 1  # Avoid division by zero

    # Convert to TPM
    mat = mat.multiply(
        1 / scaling_factor[:, np.newaxis]
    ).multiply(target_sum)

    if layer is None or layer.upper() == 'X':
        adata.X = csr_matrix(mat)
    elif layer is not None:
        adata.layers[layer] = csr_matrix(mat)
    return adata

def cpm_promoter(adata = None,
                 layer:str = None,
                 target_sum:float = None,
                 exclude_highly_expressed:bool = False,
                 max_fraction:float = 0.05,
                 ) -> ad.AnnData:
    """
    Normalize PCAM by number of gene's associated transcripts.
    """
    # Get gene's associated transcripts
    n_trans = adata.var['promoters'].str.count(';') + 1
    n_trans = n_trans.values

    # Normalize by number of gene's associated transcripts
    if layer is None or layer.upper() == 'X':
        adata.X = adata.X.multiply(1 / n_trans).tocsr()
    elif layer is not None:
        adata.layers[layer] = adata.layers[layer].multiply(1 / n_trans).tocsr()
    else:
        raise ValueError(
            "Layer should be either None, 'X' or a valid layer name."
        )

    sc.pp.normalize_total(
        adata,
        layer = layer if layer is not None and layer.upper() != 'X' else None,
        target_sum = target_sum,
        exclude_highly_expressed = exclude_highly_expressed,
        max_fraction = max_fraction,
        inplace = True
    )
    return adata

def normalize_adata(adata:ad.AnnData = None,
                    layer:str = None,
                    target_sum:float = 1e6,
                    exclude_highly_expressed:bool = False,
                    max_fraction:float = 0.05,
                    method:str = 'cpm',
                    log1p:bool = True,
                    savepath:str = None,
                    ) -> ad.AnnData:
    """
    Normalize the adata using the specified method and save if required.
    """
    # Set layer
    layer = layer if layer is not None and layer.upper() != 'X' else None

    # CPM
    if method.upper() == 'CPM':
        sc.pp.normalize_total(
            adata,
            layer = layer,
            target_sum = target_sum,
            exclude_highly_expressed = exclude_highly_expressed,
            max_fraction = max_fraction,
            inplace = True
        )
    # TPM
    elif method.upper() == 'TPM':
        adata = tpm(
            adata = adata,
            layer = layer,
            target_sum = target_sum,
        )
    # CPM for promoter chromatine accessibility matrix (PCAM)
    elif method.upper() == 'CPM_PROMOTER':
        adata = cpm_promoter(
            adata = adata,
            layer = layer,
            target_sum = target_sum,
            exclude_highly_expressed = exclude_highly_expressed,
            max_fraction = max_fraction,
        )
    
    # Log1p transform
    if log1p:
        sc.pp.log1p(adata, layer = layer, copy = False)

    # Save if required
    if savepath is not None:
        adata.write_h5ad(
            savepath,
            compression = hdf5plugin.FILTERS["zstd"],
        )
    return adata
