#!/usr/bin/env python3
"""
Fine-tuning classification script
"""
import logging
import torch
import argparse
from scdynomics import ft_kfold_classification


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)


if __name__ == "__main__":
    # Take arguments from command line
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--config_path",
        type=str,
        default="../data/configs/default.json"
    )
    argparser.add_argument("--clf_adata_path", type=str, default=None)
    argparser.add_argument("--hvg_selection_mod", type=str, default=None)
    argparser.add_argument("--nHVGs", type=int, default=None)
    argparser.add_argument("--hvg_span", type=float, default=0.3)
    argparser.add_argument("--hvg_flavor", type=str, default="seurat")
    argparser.add_argument("--mod1_layer", type=str, default=None)
    argparser.add_argument("--mod2_layer", type=str, default=None)
    argparser.add_argument("--obs_label", type=str, default='celltype')
    argparser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of folds for k-fold cross validation"
    )
    argparser.add_argument("--valid_fraction", type=float, default=0.1)
    argparser.add_argument(
        "--test_fraction",
        type=float,
        default=None,
        help="Fraction of data to be used as test set if n_folds=1"
    )
    argparser.add_argument("--stratify_test", type=bool, default=False)
    argparser.add_argument("--stratify_valid", type=bool, default=True)
    argparser.add_argument("--dataloader_worker", type=int, default=10)
    argparser.add_argument("--base_model_ckpt", type=str, default=None)
    argparser.add_argument("--unfreeze_embedder", type=bool, default=False)
    argparser.add_argument("--unfreeze_embedder_target", type=str, default="sgt")
    argparser.add_argument("--tuned_model_ckpt", type=str, default=None)
    argparser.add_argument("--test_ckpt", type=str, default="best")
    argparser.add_argument("--rand_ckpt_save_path", type=str, default=None)
    argparser.add_argument(
        "--token_dict_path",
        type=str,
        default="../data/gene_dict/token_dict.json.gz"
    )
    argparser.add_argument("--default_root_dir", type=str, default="../logs")
    argparser.add_argument("--seed", type=int, default=42)
    argparser.add_argument("--accelerator", type=str, default=None)
    args = argparser.parse_args()

    # Run k-fold classification
    ft_kfold_classification(
        config_path=args.config_path,
        clf_adata_path=args.clf_adata_path,
        hvg_selection_mod=args.hvg_selection_mod,
        nHVGs=args.nHVGs,
        hvg_span=args.hvg_span,
        hvg_flavor=args.hvg_flavor,
        mod1_layer=args.mod1_layer,
        mod2_layer=args.mod2_layer,
        obs_label=args.obs_label,
        n_folds=args.n_folds,
        valid_fraction=args.valid_fraction,
        test_fraction=args.test_fraction,
        stratify_test=args.stratify_test,
        stratify_valid=args.stratify_valid,
        dataloader_worker=args.dataloader_worker,
        base_model_ckpt=args.base_model_ckpt,
        unfreeze_embedder=args.unfreeze_embedder,
        unfreeze_embedder_target=args.unfreeze_embedder_target,
        tuned_model_ckpt=args.tuned_model_ckpt,
        test_ckpt=args.test_ckpt,
        rand_ckpt_save_path=args.rand_ckpt_save_path,
        token_dict_path=args.token_dict_path,
        default_root_dir=args.default_root_dir,
        save_callback_metrics=True,
        save_label_dict=True,
        seed=args.seed,
        accelerator=args.accelerator,
        ndevices=torch.cuda.device_count(),
    )