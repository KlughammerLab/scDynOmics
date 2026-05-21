#!/usr/bin/env python3
"""
Data splitter for scDynOmics datasets

author: jy
"""
from torch.utils.data import Dataset, Subset, DataLoader
# from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from .corpus import Tensor_Corpus



def _get_all_data(data):
    """
    Get all data in tensor format using DataLoader
    then, decompose the batch to x and y
    """
    all_data_loader = DataLoader(
        data,
        batch_size=len(data),
        shuffle=False
    )
    for i,batch in enumerate(all_data_loader):
        pass
    assert i == 0

    # batch can be (x, y) or just x; handle common container types
    if isinstance(batch, (list, tuple)):
        assert len(batch) <= 2
        if len(batch) == 2:
            x, y = batch
        else:
            x = batch[0]
            y = None
    else:
        x = batch
        y = None
    return x, y



def _get_data_labels(dataset:Dataset, query_idx:list = None):
    """
    Get labels of the query indicies from the dataset
    If indicies is None, get all data and labels from the dataset.
    """
    query_idx = query_idx \
        if query_idx is not None else range(len(dataset.adata.obs.index))
    return [
        dataset.reverse_label_dict[
            dataset.adata.obs[dataset.label_key].iloc[idx]
        ]
        for idx in query_idx
    ]


def random_split(dataset,
                 test_fraction:float = None,
                 valid_fraction:float = 0.1,
                 stratified_test:bool = False,
                 stratified_valid:bool = False,
                #  oversample_method:str = None,
                #  oversample_by:str = None,
                 random_seed:int = None,
                 ) -> tuple:
    """
    Randomly splits a dataset into training, validation, and test subsets.

    Parameters:
        **dataset**: ``scdynomics.Multimodal_Corpus``
            The input Dataset to be split.

        **test_fraction**: ``float`` (default: ``None``)
            The proportion of data allocated to the test set.

        **valid_fraction**: ``float`` (default: ``0.1``)
            The proportion of the remaining training data allocated to the validation set.

        **stratified_test**: ``bool`` (default: ``False``)
            If True, splits the test set stratifying according to the dataset's label_key.

        **stratified_valid**: ``bool`` (default: ``False``)
            If True, splits the validation set stratifying according to the dataset's label_key.

        **random_seed**: ``int`` (default: ``None``)
            Controls the randomness of the split for reproducibility.

    Returns: ``tuple``
        A tuple containing lists of (train_list, valid_list, test_list) representing the subset DataLoaders.
    """
    if stratified_test or stratified_valid:
        assert dataset.label_key is not None, \
            "Stratified split requires label_key in the dataset"
        
    # Train test split
    if test_fraction is not None:
        train_indices, test_indices, train_labels, _ = train_test_split(
            range(len(dataset.adata.obs.index)),
            dataset.adata.obs[dataset.label_key],
            test_size = test_fraction,
            stratify = dataset.adata.obs[dataset.label_key] \
                if stratified_test else None,
            random_state = random_seed,
        )
        test_list = [
            Tensor_Corpus(
                *_get_all_data(Subset(dataset, test_indices)),
                parent=dataset
            )
        ]
    else:
        train_indices = range(len(dataset.adata.obs.index))
        if dataset.label_key is not None:
            train_labels = dataset.adata.obs[dataset.label_key]
        else:
            train_labels = None
        test_list = [None]

    # Train valid split
    if valid_fraction is not None:
        train_indices, valid_indices = train_test_split(
            train_indices,
            test_size = valid_fraction,
            stratify = train_labels if stratified_valid else None,
            random_state = random_seed,
        )
        valid_list = [
            Tensor_Corpus(
                *_get_all_data(Subset(dataset, valid_indices)),
                parent=dataset
            )
        ]
        train_list = [
            Tensor_Corpus(
                *_get_all_data(Subset(dataset, train_indices)),
                parent=dataset
            )
        ]
    else:
        valid_list = [None]
        train_list = [
            Tensor_Corpus(
                *_get_all_data(Subset(dataset, train_indices)),
                parent=dataset
            )
        ]

    return train_list, valid_list, test_list


def kfold_random_split(dataset,
                       n_splits:int = 1,
                       valid_fraction:float = 0.1,
                       stratified_test:bool = False,
                       stratified_valid:bool = True,
                       random_seed:int = None,
                       ) -> tuple:
    """
    Splits the dataset into training, validation, and testing sets using K-Fold cross-validation.

    Parameters:
        **dataset**: ``scdynomics.Multimodal_Corpus``
            The input Dataset to be split.

        **n_splits**: ``int`` (default: ``1``)
            The total number of folds for cross-validation.

        **valid_fraction**: ``float`` (default: ``0.1``)
            Fraction of the fold's training data held out for validation.

        **stratified_test**: ``bool`` (default: ``False``)
            If True, utilizes StratifiedKFold instead of standard KFold for the test splits.

        **stratified_valid**: ``bool`` (default: ``True``)
            If True, the validation split within the fold is stratified.

        **random_seed**: ``int`` (default: ``None``)
            Random seed for reproducibility.

    Returns: ``tuple``
        A tuple of lists (train_list, valid_list, test_list) containing the respective subsets for each fold.
    """
    train_list = list()
    valid_list = list()
    test_list = list()
    
    # Make splitters
    if not stratified_test:
        splitter = KFold(
            n_splits=n_splits,
            shuffle=False if random_seed is None else True,
            random_state=random_seed
        ).split(dataset.adata.obs.index)
    else:
        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=False if random_seed is None else True,
            random_state=random_seed
        ).split(dataset.adata.obs.index, dataset.adata.obs[dataset.label_key])

    # Set KFold cross-validation datasets
    for fold_idx, (train_indices, test_indices) in enumerate(splitter):
        # Set the validation dataset
        test_list.append(
            Tensor_Corpus(
                *_get_all_data(Subset(dataset, test_indices)),
                parent=dataset
            )
        )

        # Set the validation dataset
        if valid_fraction is not None and valid_fraction > 0:
            # Stratified validation split
            if stratified_valid:
                stratify = _get_data_labels(dataset, train_indices)
            else:
                stratify = None
            train_indices, valid_indices = train_test_split(
                train_indices,
                test_size=valid_fraction,
                stratify=stratify,
                random_state=random_seed
            )
            valid_list.append(
                Tensor_Corpus(
                    *_get_all_data(Subset(dataset, valid_indices)),
                    parent=dataset
                )
            )
        # No validation split
        else:
            valid_list.append(None)
                
        # Set the training dataset
        train_data = Subset(dataset, train_indices)
        
        train_list.append(
            Tensor_Corpus(*_get_all_data(train_data), parent=dataset)
        )
        
        # # No oversampling
        # if oversample_method is None:
        #     # Set the training dataset
        #     train_list.append(
        #         Tensor_Corpus(*_get_all_data(train_data), parent=dataset)
        #     )
        
        # # Oversample the training data
        # else:
        #     # train_list.append(
        #     #     _oversample(
        #     #         query = train_data,
        #     #         parent = dataset,
        #     #         oversample_method = oversample_method,
        #     #         oversample_by = oversample_by,
        #     #     )
        #     # )
        #     raise NotImplementedError("Oversampling is not implemented yet")
    return train_list, valid_list, test_list
