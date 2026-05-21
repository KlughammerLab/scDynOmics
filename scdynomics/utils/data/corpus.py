#!/usr/bin/env python3
"""
Dataset corpus for scDynOmics

author: jy
"""
import torch
import numpy as np
from warnings import warn
from collections import Counter
import anndata as ad, hdf5plugin
from torch.utils.data import Dataset, Subset



class Tensor_Corpus(Dataset):
    r"""
    Dummy dataset for tensor data
    """
    def __init__(self,
                 data:torch.Tensor,
                 labels:torch.Tensor = None,
                 parent:Dataset = None
                 ):
        self.data = data
        self.labels = labels
        self.parent = parent
        self.label_key = parent.label_key \
            if parent is not None else None
        self.label_dict = parent.label_dict \
            if parent is not None else None
        self.features = parent.features \
            if parent is not None else None

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        if self.labels is None:
            return self.data[idx]
        else:
            return self.data[idx], self.labels[idx]

    def get_class_distribution(self, translate_label:bool = True):
        r"""
        Get the class distribution
        """
        class_counts = {
            k: v
            for k, v in sorted(
                Counter(self.labels.numpy()).items(),
                key=lambda item: item[1],
                reverse=True
            )
        }
        if translate_label:
            class_counts = {
                self.parent.label_dict[k]: v
                for k,v in class_counts.items()
            }
        return class_counts
    
    def stratify(self, class_label:int = None,):
        """
        Stratify the dataset by the label
        """
        if self.labels is None:
            warn("Cannot stratify a dataset without labels")
            return self
        return Subset(
            self,
            [
                i for i in range(len(self.labels))
                if self.labels[i].item() == class_label
            ]
        )
    


class Multimodal_Corpus(Dataset):
    """
    A PyTorch Dataset designed for loading and handling multimodal single-cell data.
    
    This dataset integrates with AnnData objects to extract specified modalities 
    (layers) and labels, preparing the raw data to be tokenized and ingested 
    by the model.
    """

    def __init__(self,
                 adata_path:str = None,
                 adata:ad.AnnData = None,
                 backed:bool = True,
                 monomodal:str = None,
                 layers:list = ['X'],
                 label_key:str = None,
                 squeeze_multimodal:bool = False,
                 dtype = np.float32,
                 ):
        """
        Parameters:
            **adata_path**: ``str`` (default: ``None``)
                The file path to the ``.h5ad`` file containing the dataset.

            **adata**: ``ad.AnnData`` (default: ``None``)
                An existing AnnData object. If provided, overrides ``adata_path``.

            **backed**: ``bool`` (default: ``True``)
                If True, loads the AnnData file in backed mode to minimize memory usage.

            **monomodal**: ``str`` (default: ``None``)
                Restricts the output to a single specified modality.

            **layers**: ``list`` (default: ['X'])
                A list of layers to extract and concatenate from the AnnData object.

            **label_key**: ``str`` (default: ``None``)
                The column name in ``adata.obs`` containing categorical target labels for supervised tasks.

            **squeeze_multimodal**: ``bool`` (default: ``False``)
                If True, reshapes the output tensor to (1, -1, 1).

            **dtype**: ``type`` (default: ``np.float32``)
                The numpy data type for the returned arrays.
        """
        self.monomodal = monomodal
        self.squeeze_multimodal = squeeze_multimodal
        self.layers = layers
        self.label_key = label_key
        self.dtype = dtype
        self.adata_path = adata_path
        self.adata_backed = backed

        # Load the adata
        if adata is not None:
            self.adata = adata
        else:
            self.adata = ad.read_h5ad(adata_path, backed=backed)

        # Get the label dictionary
        self.label_dict = {
            i: label
            for i, label in enumerate(
                self.adata.obs[label_key].cat.categories
            )
        } if self.label_key is not None else None

        # Reverse the label dictionary
        self.reverse_label_dict = {
            v: k
            for k,v in self.label_dict.items()
        } if self.label_key is not None else None

    @property
    def features(self):
        return self.adata.var.index.tolist()

    def __len__(self):
        return self.adata.n_obs

    def __getitem__(self, idx):
        data = list()
        idx_data = self.adata[idx].to_memory()
        for layer in self.layers:
            # Monomodal mode
            if self.monomodal is not None and self.monomodal != layer:
                continue
            elif layer == 'X':
                data.append(idx_data.X.toarray())
            else:
                data.append(idx_data.layers[layer].toarray())
        data = np.concatenate(data, axis=0, dtype=self.dtype)

        # Squeeze the multimodal data
        if self.squeeze_multimodal and self.monomodal is None:
            data = np.reshape(data, (1, -1, 1))

        # No label
        if self.label_key is None:
            return data
        # With label
        else:
            label = self.reverse_label_dict[
                self.adata.obs[self.label_key].iloc[idx]
            ]
            return data, label

    def stratify(self,
                 class_label:int = None,
                 actual_label:str = None,
                 label_key:str = None,
                 ) -> 'Multimodal_Corpus':
        """
        Stratify the dataset by the label

        Parameters:
            **class_label**: ``int`` (default: ``None``)
                The integer label to stratify by. If provided, overrides ``actual_label``.

            **actual_label**: ``str`` (default: ``None``)
                The categorical label to stratify by. If provided, overrides ``class_label``.

            **label_key**: ``str`` (default: ``None``)
                The column name in ``adata.obs`` to use for stratification. If not provided, uses the dataset's default ``label_key``.
            
        Returns: ``scdynomics.Multimodal_Corpus``
            An instance of  ``Multimodal_Corpus`` containing only the samples corresponding to the specified label.
        """
        if self.label_key is None: 
            if label_key is None:
                warn("Cannot stratify a dataset without labels")
                return self
            self.label_key = label_key
        assert label_key is None or label_key == self.label_key, \
            "Inconsistent label_key"

        if actual_label is None:
            if class_label is not None:
                actual_label = self.label_dict[class_label]
            # Both class_label and actual_label are None
            else: raise ValueError("Invalid Dataset Stratification: E0")
        # Both class_label and actual_label are not None
        elif class_label is not None:
            assert actual_label == self.label_dict[class_label], \
                "Inconsistent class_label and actual_label"

        # Stratify the dataset
        return self.__class__(
            adata_path = self.adata_path,
            adata = self.adata[
                self.adata.obs[self.label_key] == actual_label
            ].copy(),
            monomodal = self.monomodal,
            layers = self.layers,
            label_key = self.label_key,
            squeeze_multimodal = self.squeeze_multimodal,
            backed = self.adata_backed,
            dtype = self.dtype
        )



class Repr_Corpus(Multimodal_Corpus):
    """
    Representation data corpus
    """
    def __init__(self,
                 adata_path:str = None,
                 adata:ad.AnnData = None,
                 rep_key:str = 'X_pca',
                 label_key:str = None,
                 dtype = np.float32,
                 ):
        self.adata_path = adata_path
        self.rep_key = rep_key
        self.label_key = label_key
        self.dtype = dtype

        # Load the adata
        if adata is not None:
            self.adata = adata
        else:
            self.adata = ad.read_h5ad(adata_path, backed=False)

        # Get the label dictionary
        self.label_dict = {
            i: label
            for i, label in enumerate(
                self.adata.obs[label_key].cat.categories
            )
        } if self.label_key is not None else None

        # Reverse the label dictionary
        self.reverse_label_dict = {
            v: k
            for k,v in self.label_dict.items()
        } if self.label_key is not None else None

    def __getitem__(self, idx):
        data = self.adata[idx].to_memory().obsm[self.rep_key]
        # No label
        if self.label_key is None:
            return data, None
        # With label
        else:
            label = self.reverse_label_dict[
                self.adata.obs[self.label_key].iloc[idx]
            ]
            return data, label
