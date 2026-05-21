#!/usr/bin/env python3
"""
For filtering low quality cells

author: jy
"""	
import numpy as np
import pandas as pd
import scanpy as sc
from functools import reduce
import anndata as ad, hdf5plugin
from scipy.stats import median_abs_deviation


 
def qc_metrics(adata:ad.AnnData = None,
               min_genes:int = 200,
               percent_top:int = 20,
               remove_outliers:bool = True,
               log1p:bool = True,
               ) -> ad.AnnData:
    """
    QC with controling on n_genes and mt genes.

    Refering to:
    sc-best-practices.org/preprocessing_visualization/quality_control.html

    Parameters:
        **adata**: ``ad.AnnData`` (default: ``None``)
            The annotated data matrix to be filtered.
        
        **min_genes**: ``int`` (default: ``200``)
            Minimum number of genes expressed required for a cell to pass filtering.
            
        **percent_top**: ``int`` (default: ``20``)
            Proportions of counts in top-expressed genes to calculate as a QC metric.
            
        **remove_outliers**: ``bool`` (default: ``True``)
            If True, removes identified outlier cells based on median absolute deviation (MAD).
            
        **log1p**: ``bool`` (default: ``True``)
            If True, computes log1p transformed metrics during the QC process.
            
    Returns: ``ad.AnnData``
        The quality-controlled AnnData object.
    """

    def __is_outlier(adata,
                     metric: str,
                     nmads: int = 3,
                     mode: str = 'both'
                     ) -> pd.Series:
        """
        Check if a cell is an outlier based on a given metric
        """
        M = adata.obs[metric]
        upper_threshold = np.median(M) + nmads * median_abs_deviation(M)
        lower_threshold = np.median(M) - nmads * median_abs_deviation(M)
        if mode == 'both':
            return (M < lower_threshold) | (M > upper_threshold)
        elif mode == 'lower':
            return M < lower_threshold
        elif mode == 'upper':
            return M > upper_threshold

    # Filter cells based on n_genes
    sc.pp.filter_cells(adata, min_genes=min_genes)

    # Calculate the qc metrics
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars = ['mt',] if 'mt' in adata.var.columns else list(),
        inplace = True,
        percent_top = [percent_top],
        log1p = log1p
    )

    # Get outlier cells
    # nMAD copied from sc-best-practices.org, same link as above
    adata.obs['outlier'] = (
        __is_outlier(
            adata, 'log1p_total_counts', 5
        ) | __is_outlier(
            adata, 'log1p_n_genes_by_counts', 5
        ) | __is_outlier(
            adata, 'pct_counts_in_top_20_genes', 5
        )
    )
    # Remove outlier cells
    if remove_outliers:
        survived_adata = adata[~adata.obs.outlier]

        # Remove mt outlier cells if mt genes are present
        if 'mt' in adata.var.columns:
            adata.obs['mt_outlier'] = (
                __is_outlier(
                    adata, 'pct_counts_mt', 3, mode='upper'
                ) | (adata.obs['pct_counts_mt'] > 8)
            )
            survived_adata = survived_adata[~survived_adata.obs.mt_outlier]
        return survived_adata
    else:
        return adata


def filter_multimodal_adata(adata:ad.AnnData,
                            layers:list = [None],
                            min_genes:int = 200,
                            min_cells:int = None,
                            percent_top:int = 20,
                            remove_outliers:bool = True,
                            log1p:bool = True,
                            remove_mono:bool = False,
                            ) -> ad.AnnData:
    """
    Two QC filters to pre-process the multimodal adata.
    
    Parameters:
        **adata**: ``ad.AnnData``
            The multimodal annotated data matrix to be filtered.
            
        **layers**: ``list`` (default: ``[None]``)
            List of layers in the AnnData object corresponding to different modalities.
            
        **min_genes**: ``int`` (default: ``200``)
            Minimum number of genes expressed required for a cell to pass filtering per modality.
            
        **min_cells**: ``int`` (default: ``None``)
            Minimum number of cells required for a gene to be retained.
            
        **percent_top**: ``int`` (default: ``20``)
            Proportions of counts in top-expressed genes to calculate.
            
        **remove_outliers**: ``bool`` (default: ``True``)
            If True, removes identified outlier cells based on MADs.
            
        **log1p**: ``bool`` (default: ``True``)
            If True, computes log1p transformed metrics.
            
        **remove_mono**: ``bool`` (default: ``False``)
            If True, removes cells that only express data in a single modality.
            
    Returns: ``ad.AnnData``
        The filtered multimodal AnnData object.
    """
    assert len(layers) >= 1, "At least one modality is required"
    
    # Filter 1 - Filter low quality cells from each modality
    survived_obs = list()
    survived_vars = list()
    for l in layers:
        if l.upper() == 'X':
            input_adata = adata.copy()
        else:
            input_adata = ad.AnnData(
                adata.layers[l],
                obs=adata.obs.copy(),
                var=adata.var.copy(),
            )
        
        # Run QC and save the surviving indices
        qc_result = qc_metrics(
            input_adata,
            min_genes=min_genes,
            percent_top=percent_top,
            remove_outliers=remove_outliers,
            log1p=log1p
        )
        survived_obs.append(qc_result.obs.index)
        
        # Save survived vars
        if min_cells is not None:
            survived_vars.append(
                qc_result.var.index[
                    sc.pp.filter_genes(
                        qc_result, min_cells=min_cells, inplace=False
                    )[0]
                ]
            )

    # Union of survived_obs from either modality
    adata = adata[reduce(lambda x, y: x.union(y), survived_obs)]

    # Union of survived_vars from either modality if min_cells is specified
    if min_cells is not None:
        adata = adata[:, reduce(lambda x, y: x.union(y), survived_vars)]

    # Optional Filter 2 - Filter mono-omics cells
    if remove_mono:
        survivied_obs = [
            x
            for x in adata.obs.index
            if all(adata[x].layers[l].sum() > 0 for l in layers)
        ]
        adata = adata[survivied_obs]

    return adata
