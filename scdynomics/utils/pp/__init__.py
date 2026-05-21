#!/usr/bin/env python3
"""
For preprocessing the data

author: jy
"""	
import logging
import scanpy as sc
import anndata as ad, hdf5plugin
from .qc import filter_multimodal_adata, qc_metrics
from .normalize import normalize_adata
from .align import align_genes_to_reference, stratify_genes_to_reference, remove_mt_genes


log = logging.getLogger(__name__)



def pipeline(adata:ad.AnnData,
             ref_adata:ad.AnnData = None,
             ref_adata_path:str = None,
             layers:list = [None],
             matching_strategy:str = 'stratify', # 'align' or 'stratify'
             handle_duplicated:str = 'sum',
             remove_mt:bool = True,
             filtering:bool = True,
             min_genes:int = 200,
             min_cells:int = None,
             percent_top:int = 20,
             remove_outliers:bool = True,
             log1p:bool = True,
             remove_mono:bool = False,
             normalizing:bool = True,
             target_sum:float = 1e6,
             exclude_highly_expressed:bool = False,
             max_fraction:float = 0.05,
             methods:list = ['cpm'], # 'cpm', 'tpm', 'cpm_promoter'
             n_top_genes:int = None,
             hvg_flavor:str = 'seurat_v3',
             savepath:str = None,
             **kwargs
            ) -> ad.AnnData:
    """
    A comprehensive pipeline for pre-processing the AnnData object.

    This function chains together gene alignment, mitochondrial gene removal, quality control 
    (QC) filtering, normalization, and highly variable gene (HVG) selection.

    Parameters:
        **adata**: ``ad.AnnData``
            The input annotated data matrix to be pre-processed.
            
        **ref_adata**: ``ad.AnnData`` (default: ``None``)
            A reference AnnData object used to align or stratify genes.
            
        **ref_adata_path**: ``str`` (default: ``None``)
            File path to load the reference AnnData from an `.h5ad` file if `ref_adata` is not directly provided.
            
        **layers**: ``list`` (default: ``[None]``)
            List of layer names to apply QC and normalization to. `None` applies to `adata.X`.
            
        **matching_strategy**: ``str`` (default: ``'stratify'``)
            The strategy to match genes with the reference. Valid options are ``'align'`` or ``'stratify'``.
            
        **handle_duplicated**: ``str`` (default: ``'sum'``)
            Method to handle duplicated genes during alignment.
            
        **remove_mt**: ``bool`` (default: ``True``)
            If True, removes mitochondrial genes from the dataset.
            
        **filtering**: ``bool`` (default: ``True``)
            If True, applies quality control metrics to filter cells and genes.
            
        **min_genes**: ``int`` (default: ``200``)
            Minimum number of genes expressed required for a cell to pass QC.
            
        **min_cells**: ``int`` (default: ``None``)
            Minimum number of cells a gene must be expressed in to be kept.
            
        **percent_top**: ``int`` (default: ``20``)
            Proportions of counts in top-expressed genes used to calculate a QC metric.
            
        **remove_outliers**: ``bool`` (default: ``True``)
            If True, removes outlier cells based on QC metrics calculations.
            
        **log1p**: ``bool`` (default: ``True``)
            If True, computes log1p transformed metrics and applies log1p after normalization.
            
        **remove_mono**: ``bool`` (default: ``False``)
            If True, removes mono-omics cells when filtering multimodal data.
            
        **normalizing**: ``bool`` (default: ``True``)
            If True, normalizes the data layers.
            
        **target_sum**: ``float`` (default: ``1e6``)
            Target sum for total count normalization (e.g., 1e6 for CPM).
            
        **exclude_highly_expressed**: ``bool`` (default: ``False``)
            If True, excludes highly expressed genes from the size factor computation.
            
        **max_fraction**: ``float`` (default: ``0.05``)
            Maximum fraction of counts for a gene to not be considered highly expressed.
            
        **methods**: ``list`` (default: ``['cpm']``)
            List of normalization methods matching the length of `layers`. 
            Supported methods include ``'cpm'``, ``'tpm'``, and ``'cpm_promoter'``.
            
        **n_top_genes**: ``int`` (default: ``None``)
            Number of highly variable genes to select. If `None`, HVG selection is skipped.
            
        **hvg_flavor**: ``str`` (default: ``'seurat_v3'``)
            The flavor used for selecting highly variable genes.
            
        **savepath**: ``str`` (default: ``None``)
            If provided, saves the final processed AnnData to this path with zstd compression.
            
        **kwargs**:
            Additional keyword arguments passed to `sc.pp.highly_variable_genes`.

    Returns: ``ad.AnnData``
        The fully pre-processed AnnData object.
    """
    assert len(layers) == len(methods), \
        'The number of layers and methods should be the same'
    # Check for HVG selection
    if n_top_genes is not None:
        assert len(layers) == 1, \
            "HVG selection is only supported for monomodal data, " + \
            "please set n_top_genes to None for multimodal data."
        if hvg_flavor in ['seurat_v3', 'seurat_v3_paper']:
            adata.layers['temp'] = adata.X \
                if layers[0] is None else adata.layers[layers[0]]

    # Load reference adata if necessary
    if ref_adata_path is not None and ref_adata is None:
        ref_adata = ad.read_h5ad(ref_adata_path, backed = 'r')
    elif ref_adata is not None and ref_adata_path is not None:
        raise ValueError(
            "Both ref_adata and ref_adata_path are provided, " +
            "only one of them should be provided."
        )
    
    # Align genes to reference
    if matching_strategy == 'align':
        if adata.var.index.equals(ref_adata.var.index):
            log.info("Genes are already aligned to the reference.")
        else:
            adata = align_genes_to_reference(
                input_adata = adata,
                ref_adata = ref_adata,
                handle_duplicated = handle_duplicated,
            )
    elif matching_strategy == 'stratify':
        adata = stratify_genes_to_reference(
            input_adata = adata, ref_adata = ref_adata,
        )
    else:
        raise ValueError(
            f"Invalid matching strategy: {matching_strategy}."
            f"Choose from 'align' or 'stratify'."
        )
    
    # Remove mitochondrial genes if required
    if remove_mt:
        adata = remove_mt_genes(adata)

    # QC 
    if filtering:
        if len(layers) > 1:
            adata = filter_multimodal_adata(
                adata = adata,
                layers = layers,
                min_genes = min_genes,
                min_cells = min_cells,
                percent_top = percent_top,
                log1p = log1p,
                remove_outliers = remove_outliers,
                remove_mono = remove_mono
            )
        else:
            adata = qc_metrics(
                adata = adata,
                min_genes = min_genes,
                percent_top = percent_top,
                remove_outliers = remove_outliers,
                log1p = log1p,
            )
            if min_cells is not None:
                assert matching_strategy != 'align', \
                    "We might added missing genes in the 'align' strategy" + \
                    "so we cannot filter genes by min_cells in this case."
                sc.pp.filter_genes(adata, min_cells=min_cells)

        # Update raw if exists
        if adata.raw is not None:
            adata.raw = adata.raw[adata.obs.index, adata.var.index]
    
    # Normalize
    if normalizing:
        for layer, method in zip(layers, methods):
            adata = normalize_adata(
                adata = adata,
                layer = layer,
                target_sum = target_sum,
                exclude_highly_expressed = exclude_highly_expressed,
                max_fraction = max_fraction,
                method = method,
                log1p = log1p,
            )
    
    # HVG selection
    if n_top_genes is not None:
        sc.pp.highly_variable_genes(
            adata,
            layer = layers[0] \
                if hvg_flavor not in ['seurat_v3', 'seurat_v3_paper']
                else 'temp',
            flavor=hvg_flavor,
            n_top_genes=n_top_genes,
            subset=True,
            **kwargs
        )
        # Remove the temp layer if exists
        if 'temp' in adata.layers:
            del adata.layers['temp']

    # Save if required
    if savepath is not None:
        adata.write_h5ad(
            savepath,
            compression = hdf5plugin.FILTERS["zstd"],
        )
    return adata