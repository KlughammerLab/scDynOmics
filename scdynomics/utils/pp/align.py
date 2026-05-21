#!/usr/bin/env python3
"""
Formatting the data for scDynOmics

author: jy
"""	
import logging
import warnings
import numpy as np
import scipy.sparse as sp
from functools import lru_cache
import anndata as ad, hdf5plugin
from intervaltree import IntervalTree
import scdynomics.utils.json as JSON


log = logging.getLogger(__name__)



@lru_cache(maxsize=100000)
def parse_peak_id(peak_id: str) -> tuple:
    """
    Parses the peak to extract the chromosome, start, and end positions.
    Moved outside the class to prevent @lru_cache from holding 'self' in memory.

    :param peak_id: A string in the format "chr:start-end"
    :return: A tuple of (chromosome, start, end)
    """
    try:
        chr_name, positions = peak_id.split(':')
        start, end = map(int, positions.split('-'))
        return chr_name, start, end
    except Exception as e:
        log.warning(f"Error parsing peak: {peak_id}. Error: {e}")
        return None, None, None

def make_peak_interval_tree(ref_dict_path: str) -> dict:
    """
    Constructs an interval tree for each chromosome based on the promoter peaks.

    :param ref_dict_path: Path to the reference dictionary containing promoter information
    :return: A dictionary mapping chromosome names to their corresponding interval trees
    """
    ref_dict = JSON.decode(ref_dict_path)

    # Build an optimized lookup structure using IntervalTrees
    result = dict()
    
    for chrom, peaks in ref_dict['promoters'].items():
        result[chrom] = IntervalTree()
        for peak_id, genes_info in peaks.items():
            chrom, start, end = parse_peak_id(peak_id)
            if start is not None:
                # Extract the list of genes for this reference peak
                # +1 to end because IntervalTree uses half-open intervals [start, end)
                genes = [x['gene'] for x in genes_info]
                result[chrom].addi(start, end + 1, genes)
            else:
                log.warning(f"Skipping invalid peak: {peak_id} in chromosome {chrom}")
    return result

def get_peak_promoter_map(peaks, # peak ids to be mapped
                          map_dict: dict = None,
                          promoter_trees: dict = None,        
                          ref_dict_path: str = None
                          ) -> dict:
    """
    Map the peaks to the genes' promoters.
    """
    # Initialize
    ignored_chr = dict()
    map_dict = map_dict if map_dict is not None else dict()
    if promoter_trees is None:
        if ref_dict_path is None:
            raise ValueError(
                "Either promoter_trees or ref_dict_path must be provided"
                )
        promoter_trees = make_peak_interval_tree(ref_dict_path)
    
    # Update the peak dictionary
    for peak_id in peaks:
        # Skip if the peak is already in the dictionary
        if peak_id in map_dict:
            continue

        # Parse the peak
        chrom, start, end = parse_peak_id(peak_id)

        # Standardize mitochondrial chromosome naming
        if chrom == 'chrM':
            chrom = 'chrMT'
        
        # Query the interval tree for overlaps
        if chrom in promoter_trees:
            # Find all overlapping reference promoters
            # +1 to the end because IntervalTree uses half-open intervals [start, end)
            overlaps = promoter_trees[chrom].overlap(start, end + 1)
            
            if overlaps:
                mapped_genes = set()
                for interval in overlaps:
                    # interval.data contains the list of genes we stored earlier
                    mapped_genes.update(interval.data)
                map_dict[peak_id] = list(mapped_genes)
        else:
            if chrom not in ignored_chr:
                ignored_chr[chrom] = ignored_chr.get(chrom, 0) + 1
    
    # Warn about any chromosomes that were not found in the reference
    if len(ignored_chr) > 0:
        warnings.warn(
            f"Some chromosomes were not found in the reference and were ignored: {ignored_chr}"
        )
    
    return map_dict

def align_peaks_to_reference(query_adata: ad.AnnData,
                             ref_adata: ad.AnnData,
                             ref_dict_path: str = None,
                             map_dict: dict = None,
                             save_path: str = None
                             ) -> ad.AnnData:
    """
    Align peaks in adata with ref using the peak-gene map.

    Curate the raw ATAC-seq data to include only promoter peaks.
    Uses highly-optimized sparse matrix multiplication.

    Instead of iterating over cells and adding vectors, we compute the entire
    aggregation instantly using a dot product.
    Query shape: (n_cells, n_peaks) @ M shape: (n_peaks, n_genes) -> (n_cells, n_genes)
    TBTested
    """
    if map_dict is None:
        map_dict = get_peak_promoter_map(
            peaks=query_adata.var.index,
            ref_dict_path=ref_dict_path
        )

    # Create a lookup dictionary for gene indices
    gene_to_idx = {
        gene: idx
        for idx, gene in enumerate(ref_adata.var.index)
    }
    
    # Prepare lists to build a sparse mapping matrix
    row_indices = []
    col_indices = []
    values = []
    for i, peak in enumerate(query_adata.var.index):
        if peak in map_dict:
            for gene in map_dict[peak]:
                if gene in gene_to_idx:
                    row_indices.append(i)                   # Peak index
                    col_indices.append(gene_to_idx[gene])   # Gene index
                    values.append(1.0)                      # Weight
                else:
                    warnings.warn(f"'{gene}' not found in reference")

    # Create the mapping matrix M of shape (n_peaks, n_genes)
    n_peaks = query_adata.shape[1]
    n_genes = ref_adata.n_vars
    
    # Calculate the sparse mapping matrix
    map_mat = sp.csr_matrix(
        (values, (row_indices, col_indices)),
        shape=(n_peaks, n_genes)
    )

    # Create the resulting AnnData object
    result = ad.AnnData(
        X = query_adata.X @ map_mat,
        obs = query_adata.obs,
        var = ref_adata.var
    )

    if save_path is not None:
        log.info(f"Saving to {save_path}...")
        result.write_h5ad(save_path, compression=hdf5plugin.FILTERS["zstd"])
        
    return result

def remove_mt_genes(adata:ad.AnnData,):
    """
    Remove mitochondrial genes from adata.
    The mitochondrial genes are identified by the 'mt' column in adata.var
    as in reference adata.
    """
    adata = adata[:, adata.var['mt'] != True].copy()
    adata.var = adata.var.drop(columns=['mt'])
    return adata

def stratify_genes_to_reference(input_adata:ad.AnnData,
                                ref_adata:ad.AnnData,
                               ) -> ad.AnnData:
    """
    Simply stratify genes in adata to match the reference,
        without handling duplicated genes or missing genes.
    """
    common_genes = ref_adata.var.index.intersection(input_adata.var.index)
    input_adata = input_adata[:, common_genes].copy()

    # Add var annotations from ref_adata to input_adata
    try:
        input_adata.var = input_adata.var.join(ref_adata[:, common_genes].var)
    # Handle potential duplicates
    except:
        input_adata.var = input_adata.var.join(
            ref_adata[:, common_genes].var,
            lsuffix='.original',
        )
    return input_adata

def align_genes_to_reference(input_adata:ad.AnnData,
                             ref_adata:ad.AnnData,
                             handle_duplicated:str = 'sum',
                             ) -> ad.AnnData:
    """
    Align genes in adata with ref using sparse-aware operations.
    """
    # Find ref genes missing in the original adata
    adata = input_adata.to_memory()
    # adata = input_adata.copy()

    missing_vars = set(ref_adata.var.index) - set(adata.var.index)
    if len(missing_vars) == len(ref_adata.var.index):
        raise Exception('No common genes found between adata and ref')

    # Handle records of adata.X if adata.var.index is duplicated
    if adata.var.index.has_duplicates:
        
        # Identify duplicated genes
        dup_mask = adata.var.index.duplicated(keep=False)
        duplicated_genes = set(adata.var.index[dup_mask])

        # Sum up or avergae data of duplicated
        if handle_duplicated.upper() in ['SUM', 'AVG']:

            # def __dup_process(mat,):
            #     mat = mat.toarray()
            #     for gene in set(duplicated_genes):
            #         dup_pos = adata.var.index[adata.var.index==gene]
            #         rec = mat[:, dup_pos].sum(axis=1).astype(mat.dtype)
                    
            #         # Average data of duplicated
            #         if handle_duplicated.upper() == 'AVG':
            #             rec = int(rec / len(dup_pos))
                    
            #         # Match up the shape with duplicated records in adata
            #         mat[:, dup_pos] = np.vstack(
            #             [rec for _ in range(len(dup_pos))]
            #         ).transpose()
            #     return mat

            def __dup_process(mat):
                """
                Ensure matrix is in CSC format for fast column slicing
                """
                if not sp.isspmatrix_csc(mat):
                    mat = mat.tocsc()
                
                for gene in duplicated_genes:
                    # Find integer locations of the duplicated columns
                    dup_pos = np.where(adata.var.index == gene)[0]
                    
                    # Extract, sum, and keep sparse
                    rec = mat[:, dup_pos].sum(axis=1)
                    
                    if handle_duplicated.upper() == 'AVG':
                        rec = (rec / len(dup_pos)).astype(mat.dtype)
                    else:
                        rec = rec.astype(mat.dtype)
                    
                    # Update the first occurrence with the combined data
                    mat[:, dup_pos[0]] = rec
                    
                    # Zero out the other duplicates so they drop cleanly later
                    for pos in dup_pos[1:]:
                        mat[:, pos] = 0
                        
                return mat.tocsr() # Convert back to CSR for general use
            
            adata.X = __dup_process(adata.X) 
            for layer in adata.layers:
                adata.layers[layer] = __dup_process(adata.layers[layer])

            # Drop the extra duplicates
            adata = adata[:, ~adata.var.index.duplicated(keep='first')]
        else:
            adata = adata[
                :, ~adata.var.index.duplicated(keep=handle_duplicated)
            ]
            # Safe fallback if they provide 'first', 'last', or False
            # Defaults to 'first' if an invalid string was passed
            keep_val = handle_duplicated \
                if handle_duplicated in ['first', 'last', False] else 'first'
            adata = adata[:, ~adata.var.index.duplicated(keep=keep_val)]

    # Add missing genes to adata efficiently using sparse matrices
    if missing_vars:
        new_index = adata.var.index.tolist() + list(missing_vars)
        
        # def __add_missing_genes(mat,):
        #     """
        #     add zeros to the right, not very efficient
        #     but the shape modifcation trick may not be working(?)
        #     """
        #     return  sp.csr_matrix(
        #         np.hstack((
        #             mat.toarray(),
        #             np.zeros((adata.shape[0], len(missing_vars)))
        #         )),
        #         shape=(adata.n_obs, len(new_index))
        #     )

        def __add_missing_genes(mat):
            """
            Create a completely empty sparse matrix of the right shape
            """
            zeros = sp.csr_matrix(
                (adata.n_obs, len(missing_vars)),
                dtype=mat.dtype
            )
            # Horizontally stack natively in sparse format
            return sp.hstack([mat, zeros]).tocsr()
        
        # Update X and layers
        ans = ad.AnnData(__add_missing_genes(adata.X), obs=adata.obs)
        ans.var.index = new_index
        for layer in adata.layers:
            ans.layers[layer] = __add_missing_genes(adata.layers[layer],)
    else:
        ans = adata

    # Reorder adata.var to exactly match ref_adata
    ans = ans[:, ref_adata.var.index]
    ans.var = ref_adata.var.copy()
    return ans
