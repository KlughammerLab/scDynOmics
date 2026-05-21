#!/usr/bin/env python3
"""
Pretraining pipeline
"""
import torch
from torch.utils.data import DataLoader
from pytorch_lightning import Trainer, seed_everything
import scdynomics.utils.json as JSON
from scdynomics.utils.trainer import (
    set_accelerator,
    cal_accum_grad_batches,
    make_callbacks,
)
from scdynomics.utils.data import Multimodal_Corpus
from scdynomics.pt.reconstructor import load_or_init as set_pretrainer


def bimodal(config_path:str,
            data_corpus_path:str,
            mod1_layer:str = "X",
            mod2_layer:str = "pan_promoter",
            valid_fraction:float = 0.001,
            dataloader_worker:int = 10,
            pretrainer_ckpt:str = None,
            token_dict_path:str = "../data/gene_dict/token_dict.json.gz",
            default_root_dir:str = "../logs",
            seed:int = 42,
            ndevices:int = 1,
            accelerator:str = "cpu",
            ) -> tuple:
    """
    Pretraining pipeline for bimodal data

    Parameters:
        **config_path**: ``str``
            The path to the JSON configuration file containing dataloader and trainer hyperparameters.
            
        **data_corpus_path**: ``str``
            The path to the preprocessed data corpus file.
            
        **mod1_layer**: ``str`` (default: ``"X"``)
            The layer name of modality 1 in the data corpus file.
            
        **mod2_layer**: ``str`` (default: ``"pan_promoter"``)
            The layer name of modality 2 in the data corpus file. 
            
        **valid_fraction**: ``float`` (default: ``0.001``)
            The fraction of the data to be reserved for validation.
            
        **dataloader_worker**: ``int`` (default: ``10``)
            The number of workers to be used for data loading.
            
        **pretrainer_ckpt**: ``str`` (default: ``None``)
            The path to an existing pretrainer checkpoint file.
            If None, the model will be randomly initialized and trained from scratch.
            
        **token_dict_path**: ``str`` (default: ``"../data/gene_dict/token_dict.json.gz"``)
            The path to the token dictionary file used to map genes to tokens.
            
        **default_root_dir**: ``str`` (default: ``"../logs"``)
            The default root directory for saving PyTorch Lightning logs and checkpoints.
            
        **seed**: ``int`` (default: ``42``)
            The random seed for reproducibility across runs.
            
        **ndevices**: ``int`` (default: ``1``)
            The number of accelerator devices to be used for training.
            
        **accelerator**: ``str`` (default: ``"cpu"``)
            The accelerator to be used for training.
            It can be "auto", "cuda", "mps", or "cpu".

    Returns: ``tuple``
        **trainer**: ``pytorch_lightning.Trainer``
            The instantiated and executed pytorch_lightning.Trainer object.
        **model**: ``Masked_Pretrainer``
            The trained pretrainer model object.
    """
    # Set seed
    seed_everything(seed)
    torch.set_float32_matmul_precision("medium")

    # Load the config file
    config = JSON.decode(config_path)
    dl_hparams = config["dataloader_hparams"]

    # Load training data corpus
    full_data = Multimodal_Corpus(
        data_corpus_path,
        layers = [mod1_layer, mod2_layer],
        backed = False,
    )

    # Split train and validation data
    train_data_size = int(1-valid_fraction * len(full_data))
    train_data, val_data = torch.utils.data.random_split(
        full_data,
        [train_data_size, len(full_data) - train_data_size]
    )
    train_data = DataLoader(
        train_data,
        num_workers = dataloader_worker,
        batch_size = dl_hparams["batch_per_device"],
        shuffle = True
    )
    val_data = DataLoader(
        val_data,
        num_workers = dataloader_worker,
        batch_size = dl_hparams["batch_per_device"],
        shuffle = False
    )

    # Init trainer
    trainer = Trainer(
        devices = ndevices,
        accelerator = set_accelerator(accelerator),
        default_root_dir = default_root_dir,
        accumulate_grad_batches = cal_accum_grad_batches(config, ndevices),
        # enable_checkpointing = False,
        callbacks = make_callbacks(config),
        **config["trainer_hparams"]
    )

    # Load or initialize the pretrainer model
    model = set_pretrainer(
        ckpt_path = pretrainer_ckpt,
        token_dict_path = token_dict_path,
        config = config,
    )
    
    # Train the model
    trainer.fit(
        model = model,
        train_dataloaders = train_data,
        val_dataloaders = val_data,
        ckpt_path = pretrainer_ckpt,
    )
    return trainer, model