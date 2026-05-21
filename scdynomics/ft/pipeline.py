"""
Fine-tuning pipeline
"""
import os
import copy
import logging
import torch
import numpy as np
import scanpy as sc
import pandas as pd
import anndata as ad, hdf5plugin
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
import pytorch_lightning as pl
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.profilers import PyTorchProfiler
import scdynomics.utils.json as JSON
from scdynomics.utils.trainer import (
    set_accelerator,
    cal_accum_grad_batches,
    make_callbacks,
)


log = logging.getLogger(__name__)
from scdynomics import FT_MLP_Classifier
from scdynomics.pt.reconstructor import load_or_init
from scdynomics.utils.data import Multimodal_Corpus
from scdynomics.utils.data import kfold_random_split, random_split



def set_layers_and_embed_mod(mod1_layer:str = None,
                              mod2_layer:str = None
                              ) -> tuple:
    """
    Set the layers and embed_mod for the pretrainer partitioning.

    Parameters:
        **mod1_layer**: ``str``
            The layer name of modality 1 in the data corpus file.
            
        **mod2_layer**: ``str``
            The layer name of modality 2 in the data corpus file.
    
    Returns: ``tuple``
        **layers**: ``list``
            The list of layer names to be used for training.
        **embed_mod**: ``list``
            The list of embedding modality indices needed by the pretrainer.
    """
    layers = list()
    embed_mod = list()
    if mod1_layer is not None:
        layers.append(mod1_layer)
        embed_mod.append(0)
    if mod2_layer is not None:
        layers.append(mod2_layer)
        embed_mod.append(1)
    assert len(layers) > 0, "No layers selected"
    return layers, embed_mod

def set_pretrainer(clf_data:Multimodal_Corpus,
                    embed_mod:list = None,
                    base_model_ckpt:str = None,
                    token_dict_path:str = None,
                    config = None,
                    ) -> tuple:
    """
    Load the pretrainer from checkpoint if provided,
    otherwise initialize a new one.
    """
    # Load or init base model
    pretrainer = load_or_init(
        ckpt_path = base_model_ckpt,
        token_dict_path = token_dict_path,
        config = config,
    )

    # Partition the pretrainer model
    keep_genes = pretrainer.partition(
        embed_mod = embed_mod,
        query_genes = clf_data.adata.var_names,
    )
    clf_data.adata = clf_data.adata[:, keep_genes]
    return pretrainer, clf_data

def kfold_clf(config_path:str,
              clf_adata_path:str,
              hvg_selection_mod:str = None,
              nHVGs:int = 2000,
              hvg_span:float = 0.3,
              hvg_flavor:str = "seurat",
              mod1_layer:str = None,
              mod2_layer:str = None,
              obs_label:str = "celltype",
              n_folds:int = 5,
              valid_fraction:float = 0.001,
              test_fraction:float = None,
              stratify_test:bool = False,
              stratify_valid:bool = True,
              dataloader_worker:int = 10,
              base_model_ckpt:str = None,
              unfreeze_embedder:bool = True,
              unfreeze_embedder_target:str = "sgt",
              tuned_model_ckpt:str = None,
              test_ckpt:str = "best",
              rand_ckpt_save_path:str = None,
              token_dict_path:str = "../data/gene_dict/token_dict.json.gz",
              default_root_dir:str = "../logs",
              save_callback_metrics:bool = True,
              save_label_dict:bool = True,
              seed:int = 42,
              ndevices:int = 1,
              accelerator:str = "cpu",
              ) -> tuple:
    """
    Classification pipeline for multimodal or monomodal data
    with k-fold cross validation.

    Parameters:
        **config_path**: ``str``
            Path to the JSON configuration file containing model hyperparameters.
            
        **clf_adata_path**: ``str``
            Path to the AnnData file containing the fine-tuning dataset.
            
        **hvg_selection_mod**: ``str`` (default: ``None``)
            The modality layer to base Highly Variable Gene (HVG) selection on.
            
        **nHVGs**: ``int`` (default: ``2000``)
            Number of highly variable genes to select. If None, no subsetting is performed.
            
        **hvg_span**: ``float`` (default: ``0.3``)
            The fraction of data used for the loess fit during HVG selection.
            
        **hvg_flavor**: ``str`` (default: ``"seurat"``)
            The flavor of HVG selection to use (e.g., 'seurat', 'cell_ranger').
            
        **mod1_layer**: ``str`` (default: ``None``)
            The key in ``adata.layers`` corresponding to the first modality.
            
        **mod2_layer**: ``str`` (default: ``None``)
            The key in ``adata.layers`` corresponding to the second modality.
            
        **obs_label**: ``str`` (default: ``"celltype"``)
            The key in ``adata.obs`` that contains the classification target labels.
            
        **n_folds**: ``int`` (default: ``5``)
            The number of folds for cross-validation. If 1, performs a single train-test split.
            
        **valid_fraction**: ``float`` (default: ``0.001``)
            The fraction of data to allocate for validation in each fold.
            
        **test_fraction**: ``float`` (default: ``None``)
            The fraction of data to allocate for testing (used if ``n_folds`` == 1).
            
        **stratify_test**: ``bool`` (default: ``False``)
            Whether to stratify the test split based on class labels.
            
        **stratify_valid**: ``bool`` (default: ``True``)
            Whether to stratify the validation split based on class labels.
            
        **dataloader_worker**: ``int`` (default: ``10``)
            Number of worker processes for data loading.
            
        **base_model_ckpt**: ``str`` (default: ``None``)
            Path to the pretrained foundation model checkpoint.
        
        **unfreeze_embedder**: ``bool`` (default: ``True``)
            Whether to unfreeze the initial embedding layers.
            
        **unfreeze_embedder_target**: ``str`` (default: ``"sgt"``)
            Which sub-embedding to unfreeze: ``"sgt"`` (gene-token / position embedding),
            ``"val"`` (value-bin embedding),
            or ``"all"``.
            
        **tuned_model_ckpt**: ``str`` (default: ``None``)
            Path to an existing fine-tuned model checkpoint to resume training.
            
        **test_ckpt**: ``str`` (default: ``"best"``)
            The checkpoint to load before running the test suite ("best" or "last").
            
        **rand_ckpt_save_path**: ``str`` (default: ``None``)
            Path to save the randomly initialized model (if no base model is provided).
            
        **token_dict_path**: ``str`` (default: ``"../data/gene_dict/token_dict.json.gz"``)
            Path to the gene token dictionary.
            
        **default_root_dir**: ``str`` (default: ``"../logs"``)
            Directory to save training logs and checkpoints.
            
        **save_callback_metrics**: ``bool`` (default: ``True``)
            Whether to save the accumulated training metrics to a JSON file.
            
        **save_label_dict**: ``bool`` (default: ``True``)
            Whether to save the mapping between text labels and integer classes to a JSON file.
            
        **seed**: ``int`` (default: ``42``)
            Random seed for split reproducibility.
            
        **ndevices**: ``int`` (default: ``1``)
            Number of accelerator devices to use.

        **accelerator**: ``str`` (default: ``"cpu"``)
            The accelerator to be used for training.
            It can be "auto", "cuda", "mps", or "cpu".

    Returns: ``tuple``
        **trainer**: ``pytorch_lightning.Trainer``
            The PyTorch Lightning trainer object from the final fold.
        **pretrainer**: ``Masked_Pretrainer``
            The (partitioned) base model used for encoding.
        **classifier**: ``FT_MLP_Classifier``
            The trained fine-tuning classifier model.
        **clf_data**: ``Multimodal_Corpus``
            The loaded and processed multimodal dataset corpus.
    """
    # Init
    seed_everything(seed)
    torch.set_float32_matmul_precision('medium')

    # Load the config file
    callback_metrics = dict()
    config = JSON.decode(config_path)
    dl_hparams = config["dataloader_hparams"]
    token_dict = JSON.decode(token_dict_path)

    # Set the layers
    layers, embed_mod = set_layers_and_embed_mod(mod1_layer, mod2_layer)

    # HVG selection
    adata = None
    if nHVGs is not None:
        adata = ad.read_h5ad(clf_adata_path)
        sc.pp.highly_variable_genes(
            adata,
            n_top_genes=nHVGs,
            subset=True,
            span = hvg_span,
            layer=hvg_selection_mod,
            flavor= hvg_flavor,
        )

    # Load tuning data corpus
    clf_data = Multimodal_Corpus(
        clf_adata_path,
        adata = adata,
        label_key = obs_label,
        layers = layers,
        backed = False,
    )

    # Load or init base model
    pretrainer, clf_data = set_pretrainer(
        clf_data = clf_data,
        embed_mod = embed_mod,
        base_model_ckpt = base_model_ckpt,
        token_dict_path = token_dict_path,
        config = config,
    )

    # Split train and test data
    if n_folds > 1:
        log.info("Performing k-fold cross validation split")
        train_list, valid_list, test_list = kfold_random_split(
            clf_data,
            n_splits = n_folds,
            valid_fraction = valid_fraction,
            stratified_test=stratify_test,
            stratified_valid=stratify_valid,
            random_seed = seed,
        )
    else:
        log.info("Performing single train-test split")
        train_list, valid_list, test_list = random_split(
            clf_data,
            test_fraction=test_fraction,
            valid_fraction=valid_fraction,
            stratified_test=stratify_test,
            stratified_valid=stratify_valid,
            random_seed=seed,
        )
    
    # Process each fold
    for i in range(n_folds):
        log.info(f"Fold {i+1}/{n_folds}")
        train_data = DataLoader(
            train_list[i],
            num_workers = dataloader_worker,
            batch_size = dl_hparams["batch_per_device"],
            shuffle = True
        )
        val_data = DataLoader(
            valid_list[i],
            num_workers = dataloader_worker,
            batch_size = dl_hparams["batch_per_device"],
            shuffle = False
        ) if valid_list[i] is not None else None
        test_data = DataLoader(
            test_list[i],
            num_workers = dataloader_worker,
            batch_size = dl_hparams["batch_per_device"],
            shuffle = False
        ) if test_list[i] is not None else None

        # Init the Trainer object
        trainer = Trainer(
            devices = ndevices,
            accelerator = set_accelerator(accelerator),
            # strategy='ddp_find_unused_parameters_true',
            default_root_dir = default_root_dir + f"fold_{i+1}/",
            accumulate_grad_batches = cal_accum_grad_batches(config, ndevices),
            # profiler= PyTorchProfiler(
            #     dirpath =default_root_dir + f"fold_{i+1}/",
            #     filename = "torch_profiler",
            # )
            callbacks = make_callbacks(config),
            **config["trainer_hparams"]
        )

        # Init the classifier
        if tuned_model_ckpt is not None:
            log.info("Loading tuned model")
            classifier = FT_MLP_Classifier.load_from_checkpoint(
                tuned_model_ckpt,
                map_location = "cpu",
                base_model = copy.deepcopy(pretrainer),
                token_dict = token_dict,
            )
        else:
            log.info("Initializing new FT model")
            classifier = FT_MLP_Classifier(
                base_model = copy.deepcopy(pretrainer),
                unfreeze_embedder = unfreeze_embedder,
                unfreeze_embedder_target = unfreeze_embedder_target,
                n_classes = len(clf_data.label_dict),
                steps_per_epoch = len(train_data),
                **config["classifier_hparams"],
            )
            
        # Train the model
        trainer.fit(
            model=classifier,
            train_dataloaders=train_data,
            val_dataloaders=val_data,
        )
        callback_metrics[f"fold_{i+1}"] = {
            k: float(v)
            for k,v in trainer.callback_metrics.items()
        }

        # test the model
        if test_data is not None:
            log.info("Testing the model")
            trainer.test(
                model=classifier,
                dataloaders=test_data,
                ckpt_path=test_ckpt,
            )

        log.info(f"Fold {i+1}/{n_folds} done")
        for k,v in trainer.callback_metrics.items():
            callback_metrics[f"fold_{i+1}"][k] = float(v)

        log.info(f"Fold {i+1} metrics: {callback_metrics[f'fold_{i+1}']}")
    
    # Save the callback metrics
    if save_callback_metrics:
        JSON.encode(
            callback_metrics,
            os.path.join(default_root_dir, "callback_metrics.json")
        )

    # Save the label dict
    if save_label_dict:
        JSON.encode(
            clf_data.label_dict,
            os.path.join(default_root_dir, "label_dict.json")
        )

    # Save the random model checkpoint if a path is provided
    # and no base model checkpoint is used
    if base_model_ckpt is None and rand_ckpt_save_path is not None:
        log.info('Saving Random Model')
        # Write a Lightning-compatible checkpoint so the file can be loaded
        # back via Masked_Pretrainer.load_from_checkpoint(...).
        torch.save(
            {
                "state_dict": pretrainer.state_dict(),
                "hyper_parameters": dict(pretrainer.hparams),
                "pytorch-lightning_version": pl.__version__,
            },
            rand_ckpt_save_path,
        )

    return trainer, pretrainer, classifier, clf_data


def clf_predict(clf_adata:ad.AnnData = None,
                clf_adata_path:str = None,
                mod1_layer:str = None,
                mod2_layer:str = None,
                obs_label:str = None,
                label_dict_path:str = None,
                token_dict_path:str = "../data/gene_dict/token_dict.json.gz",
                base_model_ckpt:str = None,
                tuned_model_ckpt:str = None,
                outpath:str = None,
                accelerator:str = "cpu", # can be "cpu", "cuda", or "cuda:0", "cuda:1", etc.
                seed:int = 42,
                **kwargs
                ) -> tuple:
    """
    Predict the labels of the data using the fine-tuned classifier.

    Parameters:
        **clf_adata**: ``ad.AnnData`` (default: ``None``)
            The loaded AnnData object to run predictions on.
            
        **clf_adata_path**: ``str`` (default: ``None``)
            The path to the AnnData file. Must provide either this or ``clf_adata``.
            
        **mod1_layer**: ``str`` (default: ``None``)
            The layer specifying the first modality to use for prediction.
            
        **mod2_layer**: ``str`` (default: ``None``)
            The layer specifying the second modality to use for prediction.
            
        **obs_label**: ``str`` (default: ``None``)
            The key in ``adata.obs`` containing the true labels (used only to generate a classification report).
            
        **label_dict_path**: ``str`` (default: ``None``)
            Path to the JSON dictionary mapping text labels to integer classes. Required if ``obs_label`` is provided.
            
        **token_dict_path**: ``str`` (default: ``"../data/gene_dict/token_dict.json.gz"``)
            Path to the token dictionary file.
            
        **base_model_ckpt**: ``str`` (default: ``None``)
            Path to the base pretrained foundation model checkpoint.
            
        **tuned_model_ckpt**: ``str`` (default: ``None``)
            Path to the fine-tuned classifier checkpoint.
            
        **outpath**: ``str`` (default: ``None``)
            File path to save the resulting predictions (and classification report).
            
        **accelerator**: ``str`` (default: ``"cpu"``)
            The accelerator to be used for training.
            It can be "auto", "cuda", "mps", or "cpu".

        **seed**: ``int`` (default: ``42``)
            The random seed for reproducibility.

        **kwargs**: ``dict``
            Additional keyword arguments.

    Returns: ``tuple``
        **all_preds**: ``dict``
            A dictionary mapping cell IDs to their predicted class probabilities.
        **report**: ``dict`` or ``None``
            The sklearn classification report dictionary (if ``obs_label`` and ``label_dict_path`` were provided).
    """
    # Init
    seed_everything(seed)
    torch.set_float32_matmul_precision('medium')

    # Set the layers
    layers, embed_mod = set_layers_and_embed_mod(mod1_layer, mod2_layer)
    
    # Load the data
    assert (clf_adata is None) != (clf_adata_path is None), \
        "Either clf_adata or clf_adata_path must be provided, but not both"
    clf_data = Multimodal_Corpus(
        clf_adata_path,
        adata = clf_adata,
        layers = layers,
        backed = False,
    )
    
    # Load the base model
    pretrainer, clf_data = set_pretrainer(
        clf_data = clf_data,
        embed_mod = embed_mod,
        base_model_ckpt = base_model_ckpt,
        token_dict_path = token_dict_path,
    )

    # Load the fine-tuned classifier
    classifier = FT_MLP_Classifier.load_from_checkpoint(
        tuned_model_ckpt,
        map_location = "cpu",
        base_model = pretrainer,
        token_dict = JSON.decode(token_dict_path),
    ).to(accelerator)

    # Set up dataloader
    train_list, _, _ = random_split(
        clf_data,
        test_fraction=None,
        valid_fraction=None,
    )
    dataloader = DataLoader(
        train_list[0],
        batch_size=1,
        shuffle=False,
        num_workers=10,
        pin_memory=True,
    )

    # Make predictions
    all_preds = dict()
    for ind, x in enumerate(dataloader):
        cell_id = clf_data.adata.obs.index[ind]
        with torch.no_grad():
            all_preds[cell_id] = classifier.predict(
                x.to(classifier.device)
            )[0].tolist()

    # Save predictions to file if outpath is provided
    if outpath is not None:
        JSON.encode(all_preds, outpath,)
        log.info(f"Predictions saved to {outpath}")

    # If label key is provided, print classification report
    report = None
    if obs_label is not None and label_dict_path is not None:
        label_dict = {
            v: int(k)
            for k, v in JSON.decode(label_dict_path).items()
        }
        y_true = [
            label_dict[clf_data.adata.obs[obs_label][cell_id]]
            for cell_id in clf_data.adata.obs.index
        ]
        y_pred = [
            np.argmax(all_preds[cell_id])
            for cell_id in clf_data.adata.obs.index
        ]
        report = classification_report(
            y_true,
            y_pred,
            output_dict=True,
        )
        # Save the classification report to file if outpath is provided
        if outpath is not None:
            path = outpath.replace(".json", ".report.json")
            JSON.encode(report, path,)
            log.info(f"Classification report saved to {path}")
    return all_preds, report
    

def clf_explain(clf_adata:ad.AnnData = None,
                clf_adata_path:str = None,
                mod1_layer:str = None,
                mod2_layer:str = None,
                dataloader_worker:int = 10,
                token_dict_path:str = "../data/gene_dict/token_dict.json.gz",
                base_model_ckpt:str = None,
                tuned_model_ckpt:str = None,
                explain_sample_limit:int = None,
                sample_method:str = 'top',
                explain_batch_size:int = 1,
                explain_step:int = 100,
                outpath:str = None,
                accelerator:str = "cpu", # can be "cpu", "cuda", or "cuda:0", "cuda:1", etc.
                seed:int = 42,
                **kwargs
                ) -> pd.DataFrame:
    """
    Explain the fine-tuned classifier's predictions using integrated gradients.

    Parameters:
        **clf_adata**: ``ad.AnnData`` (default: ``None``)
            The loaded AnnData object containing the dataset to be explained.
            
        **clf_adata_path**: ``str`` (default: ``None``)
            The path to the AnnData file. Must provide either this or ``clf_adata``.
            
        **mod1_layer**: ``str`` (default: ``None``)
            The layer specifying the first modality to use.
            
        **mod2_layer**: ``str`` (default: ``None``)
            The layer specifying the second modality to use.
            
        **dataloader_worker**: ``int`` (default: ``10``)
            Number of worker processes for data loading.
            
        **token_dict_path**: ``str`` (default: ``"../data/gene_dict/token_dict.json.gz"``)
            Path to the token dictionary file mapping genes to indices.
            
        **base_model_ckpt**: ``str`` (default: ``None``)
            Path to the base pretrained foundation model checkpoint.
            
        **tuned_model_ckpt**: ``str`` (default: ``None``)
            Path to the fine-tuned classifier checkpoint to be explained.
            
        **explain_sample_limit**: ``int`` (default: ``None``)
            The maximum number of samples from the dataset to compute explanations for.
            If None, explains all samples in the query dataset.
            
        **sample_method**: ``str`` (default: ``'top'``)
            The method used to sample cells for explanation.
            - 'top': Selects the top N samples with the highest predicted probability for their predicted class.
            - 'distribution': Sample the indices across the enitre distribution of the selected samples, ensuring coverage across confidence levels.
            
        **explain_batch_size**: ``int`` (default: ``1``)
            Batch size to use during the explanation generation.
            
        **explain_step**: ``int`` (default: ``100``)
            The number of interpolation steps to use for the integrated gradients approximation.
            Higher numbers provide better accuracy at the cost of computation time.
            
        **outpath**: ``str`` (default: ``None``)
            File path to save the resulting explanations as a tab-separated text file.
            
        **accelerator**: ``str`` (default: ``"cpu"``)
            The accelerator to be used for training.
            It can be "auto", "cuda", "mps", or "cpu".

        **seed**: ``int`` (default: ``42``)
            The random seed for reproducibility during sampling.
            
        **kwargs**: ``dict``
            Additional keyword arguments passed to the underlying ``explain`` method.

    Returns: ``pd.DataFrame``
        A pandas DataFrame containing the computed feature attributions/explanations for the selected samples.
    """
    # Init
    seed_everything(seed)
    torch.set_float32_matmul_precision('medium')

    # Set the layers
    layers, embed_mod = set_layers_and_embed_mod(mod1_layer, mod2_layer)
    
    # Load the data
    assert (clf_adata is None) != (clf_adata_path is None), \
        "Either clf_adata or clf_adata_path must be provided, but not both"
    clf_data = Multimodal_Corpus(
        clf_adata_path,
        adata = clf_adata,
        layers = layers,
        backed = False,
    )

    # Load the base model
    pretrainer, clf_data = set_pretrainer(
        clf_data = clf_data,
        embed_mod = embed_mod,
        base_model_ckpt = base_model_ckpt,
        token_dict_path = token_dict_path,
    )

    # Load the fine-tuned classifier
    classifier = FT_MLP_Classifier.load_from_checkpoint(
        tuned_model_ckpt,
        map_location = "cpu",
        base_model = pretrainer,
        token_dict = JSON.decode(token_dict_path),
    ).to(accelerator)

    # Set up dataset
    train_list, _, _ = random_split(
        clf_data,
        test_fraction=None,
        valid_fraction=None,
    )

    # Explain the model
    exp_answer = classifier.explain(
        dataset = train_list[0],
        exp_batch_size = explain_batch_size,
        sample_limit = explain_sample_limit,
        sample_method = sample_method,
        n_dataloader_workers = dataloader_worker,
        device = set_accelerator(accelerator),
        explain_step = explain_step,
        verbose = True,
        **kwargs
    )

    # Save the explanation answer to file if outpath is provided
    if outpath is not None:
        exp_answer.to_csv(outpath, sep="\t")
        log.info(f"Explanation saved to {outpath}")
    return exp_answer
