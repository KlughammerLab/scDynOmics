#!/usr/bin/env python3
"""
Methods to read in data.

author: jy
"""
import re
import gzip
import h5py
import tarfile
import numpy as np
import pandas as pd
import anndata as ad, hdf5plugin
from scipy.io import mmread
from scipy.sparse import csr_matrix


    
def tsv(file, header = None):
    """
    Read in a tsv file.
    """
    if file is None: raise Exception()
    if re.search(r'.gz', str(file)):
        with gzip.open(file, 'rt') as table:
            return pd.read_csv(
                table,
                delimiter = '\t',
                header = header
            )
    else:
        return pd.read_csv(
            file,
            delimiter = '\t',
            header = header
        )

def mtx(file, shape:set = None):
    """
    Read in a mtx file.
    """
    if file is None: raise Exception()
    if re.search(r'.gz', str(file)):
        with gzip.open(file, 'rt') as table:
            data = mmread(table)
    else:
        data = mmread(file)
    # Make sure data has been read in properly
    if shape is not None:
        assert shape == data.shape
    return ad.AnnData(data.tocsr().transpose())

def mex(path:str = None, scmultiomics:bool = True):
    """
    Read in 10x MEX data.
    """
    # Open file
    with tarfile.open(path, 'r:gz') as file:
        for member in file.getmembers():
            if member.isfile():
                member_file = file.extractfile(member)

                if re.search(r'features.tsv', str(member)):
                    """
                    Get Features
                    Find the boundary index between gene_exp[peaks
                    """
                    features = tsv(member_file)
                    # Set boundary according to data mode
                    if scmultiomics and len(features.columns) >= 3:
                        gene_mask = features[2].str.startswith('Gene')
                        boundary = np.argmax(~gene_mask)
                    else:
                        boundary = 0

                elif re.search(r'barcodes.tsv', str(member)):
                    """ Get Barcodes """
                    barcodes = tsv(
                        member_file
                    ).values.astype(np.str_).flatten()

                elif re.search(r'matrix.mtx', str(member)):
                    """ Read matrix file """
                    adata = mtx(member_file)	
    adata.obs.index = barcodes
    return adata, features, boundary

def csv(path:str = None, sep:str = ',', mode:str = 'gex'):
    """
    Extract GEX data from CSV files.
    scRNA and scATAC data are stored in separate files.
    """
    # Open the RNA file
    with gzip.open(path, 'rt') as file:
        matrix = pd.read_csv(file, sep=sep, index_col=0)
        # Create an AnnData object
        adata = ad.AnnData(X = csr_matrix(matrix.values.T,))
        adata.obs.index = matrix.columns
        if mode == 'gex':
            adata.var.index = matrix.index
        elif mode == 'atac':
            # Change ID patterns for some weird peak annotations
            if re.search(r'.*?-.*?-.*?', matrix.index[0]):
                adata.var.index = [
                    re.sub(r"(\w+)-(\w+)-(\w+)", r"\1:\2-\3", x)
                    for x in matrix.index
                ]
            else:
                adata.var.index = matrix.index
    return adata

def scMultiomics_10x_h5(path:str = None,):
    """
    Read in 10x H5 data.
    Tested with 10x datasets, not sure what out other data.
    """

    # Open file
    with h5py.File(path, 'r') as file:
        barcodes = file['matrix']['barcodes'][:].astype(np.str_).flatten()

        """
        Get Features
        Find the boundary index between gene_exp[peaks
        """
        features = file['matrix']['features']
        gene_mask = np.core.defchararray.startswith(
            features['feature_type'][:], b'Gene'
            )
        boundary = np.argmax(~gene_mask)

        # Get Coordiantes and Data
        rows = file['matrix']['indices'][:]
        temp = file['matrix']['indptr'][:]
        cols = [
            i for i,col in enumerate(temp[1:]) for _ in range(col-temp[i])
            ]
        data = file['matrix']['data'][:]

        # Make the sparse data
        vars = features['id'][:].astype(np.str_).flatten()
        adata = ad.AnnData(
            csr_matrix(
                (data, (rows, cols)),
                shape = (len(vars), len(barcodes))
            ).T,
        )
        adata.obs.index = barcodes
        adata.var.index = vars

        # Separate GEX and Peaks
        gex = adata[:, :boundary-1]
        peaks = adata[:, boundary:]

    return gex, peaks

def scMultiomics_10x_mex(path:str = None):
    """
    Read in 10x MEX data.
    Tested with 10x datasets, not sure what out other data.
    
    Extract data from MEX (.tar.gz) file.
    """
    adata, features, boundary = mex(path)
    adata.var.index = features[0]
    # Separate GEX and Peaks
    gex = adata[:, :boundary-1]
    peaks = adata[:, boundary:]
    return gex, peaks

def scMultiomics_mex_split(rna_path:str = None, atac_path:str = None,):
    """
    Extract data from MEX (.tar.gz) files.
    scRNA and scATAC data are stored in separate files.

    NOT FINISHED!
    """
    # read GEX from scRNA
    gex, features, _ = mex(rna_path)
    gex.var.index = features[0]
    
    # read ATAC from scATAC
    peaks, features, _ = mex(atac_path)
    assert re.search(r':*-', features[0][0])
    peaks.var.index = features[0]

    return gex, peaks

def scMultiomics_csv_split(rna_path:str, atac_path:str, sep:str = ','):
    """
    Extract data from CSV files.
    scRNA and scATAC data are stored in separate files.
    """
    return csv(rna_path, sep, 'gex'), csv(atac_path, sep, 'atac')
    