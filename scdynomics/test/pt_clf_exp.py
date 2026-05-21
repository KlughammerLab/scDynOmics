#!/usr/bin/env python3
"""
Instlallation confirmation test for classification type tasks.
"""
import os
import shutil
import logging
import torch
from pytorch_lightning import seed_everything
from .tools import get_ckpt_path
from scdynomics.pt.pipeline import bimodal as bimodal_pt
from scdynomics.ft.pipeline import kfold_clf, clf_explain, clf_predict
from scdynomics.utils.trainer import set_accelerator


log = logging.getLogger(__name__)


def main(log_dir:str = None,
         dataloader_worker:int = 10,
         skip_pt:bool = False,
         ft_ngenes:int = 100,
         seed:int = 42,
         token_dict_path:str = "../data/gene_dict/token_dict.json.gz",
         pt_config_path:str = "../data/config/mm10.pt.sample.json",
         pt_data_path:str = "../data/sample/mm10.100sample.h5ad",
         pt_modalities:list = ["X", "pan_promoter"],
         ft_config_path:str = "../data/config/tiny.adapter.clf.json",
         ft_data_path:str = "../data/sample/Tbx6WT.h5ad",
         ft_modalities:list = ["X"],
         ft_label_key:str = "cell_state",
         ft_test_fraction:float = 0.2,
         ft_valid_fraction:float = 0.1,
         ft_stratified_test:bool = True,
         ft_stratified_valid:bool = True,
         accelerator:str = "cpu",
         **kwargs
         ):
    """
    Simple test pipeline for pretraining, fine-tuning,
    and explainability of scDynOmics in classification tasks.
    """
    # Init
    seed_everything(seed)
    torch.set_float32_matmul_precision('medium')
    os.makedirs(log_dir, exist_ok=True)
    
    # Set the accelerator
    accelerator = set_accelerator(accelerator)

    # Pretraining test
    if not skip_pt:
        bimodal_pt(
            config_path = pt_config_path,
            data_corpus_path = pt_data_path,
            mod1_layer = pt_modalities[0],
            mod2_layer = pt_modalities[1],
            valid_fraction = 0.1,
            dataloader_worker = dataloader_worker,
            token_dict_path = token_dict_path,
            default_root_dir = log_dir,
            seed = seed,
            ndevices = torch.cuda.device_count() if accelerator=="cuda" else 1,
            accelerator = accelerator,
        )
        log.info("Pretraining clear.")
        
    # Fine-tuning test
    ft_trainer, pt_model, clf_model, ft_data = kfold_clf(
        config_path = ft_config_path,
        clf_adata_path = ft_data_path,
        hvg_selection_mod = ft_modalities[0] \
            if ft_modalities[0] not in ["X", "x"] else None,
        nHVGs = ft_ngenes,
        hvg_flavor = "seurat",
        mod1_layer = ft_modalities[0],
        mod2_layer = ft_modalities[1] if len(ft_modalities) > 1 else None,
        obs_label = ft_label_key,
        n_folds = 1,
        valid_fraction = ft_valid_fraction,
        test_fraction = ft_test_fraction,
        stratify_test = ft_stratified_test,
        stratify_valid = ft_stratified_valid,
        dataloader_worker = dataloader_worker,
        base_model_ckpt = get_ckpt_path(log_dir) if not skip_pt else None,
        token_dict_path = token_dict_path,
        default_root_dir = log_dir,
        save_callback_metrics = False,
        save_label_dict = False,
        seed = seed,
        ndevices = torch.cuda.device_count() if accelerator=="cuda" else 1,
        accelerator = accelerator,
    )
    log.info("Fine-tuning classification clear.")

    # Prediction test
    pred_result, clf_report = clf_predict(
        clf_adata = ft_data.adata,
        mod1_layer = ft_modalities[0],
        mod2_layer = ft_modalities[1] if len(ft_modalities) > 1 else None,
        obs_label = ft_label_key,
        label_dict_path = None,
        token_dict_path = token_dict_path,
        base_model_ckpt = get_ckpt_path(log_dir) if not skip_pt else None,
        tuned_model_ckpt = get_ckpt_path(log_dir+'fold_1/'),
        outpath = log_dir+"fold_1/preds.json",
        accelerator = accelerator,
    )
    log.info("Prediction clear.")

    # Explain test
    explain_result = clf_explain(
        clf_adata = ft_data.adata,
        mod1_layer = ft_modalities[0],
        mod2_layer = ft_modalities[1] if len(ft_modalities) > 1 else None,
        dataloader_worker = dataloader_worker,
        token_dict_path = token_dict_path,
        base_model_ckpt = get_ckpt_path(log_dir) if not skip_pt else None,
        tuned_model_ckpt = get_ckpt_path(log_dir+'fold_1/'),
        explain_sample_limit = 2,
        sample_method= 'top',
        explain_batch_size = 1,
        explain_step = 100,
        outpath = log_dir+"fold_1/explain.txt",
        accelerator = accelerator,
    )
    log.info("Explainability clear.")

    # All done
    log.info("Cleaning logs")
    shutil.rmtree(os.path.join(log_dir, "lightning_logs/"))
    shutil.rmtree(os.path.join(log_dir, "fold_1/"))
    torch.cuda.empty_cache()
    log.info("Done cleaning.")
    log.info("All Green")
    return explain_result
