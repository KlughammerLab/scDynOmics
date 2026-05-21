#!/usr/bin/env python3
"""
Installation confirmation test

author: jy
"""
import os
import logging
import torch
import argparse
from pytorch_lightning import seed_everything
from scdynomics.test import pt_clf_exp_test


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)



if __name__ == "__main__":
    # Take arguments from command line
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--data_dir", type=str, default="../data")
    argparser.add_argument("--log_dir", type=str, default='./')
    argparser.add_argument("--dataloader_worker", type=int, default=10)
    argparser.add_argument("--skip_pt", type=bool, default=False)
    argparser.add_argument("--ft_ngenes", type=int, default=100)
    argparser.add_argument("--ft_epochs", type=int, default=1)
    argparser.add_argument("--seed", type=int, default=42)
    argparser.add_argument("--ft_test_fraction", type=float, default=0.2)
    argparser.add_argument("--ft_valid_fraction", type=float, default=0.1)
    argparser.add_argument("--ft_stratified_test", type=bool, default=True)
    argparser.add_argument("--ft_stratified_valid", type=bool, default=True)
    argparser.add_argument("--accelerator", type=str, default="cpu")
    args = argparser.parse_args()

    # Init
    seed_everything(42)
    torch.set_float32_matmul_precision('medium')
    os.makedirs(args.log_dir, exist_ok=True)

    # Run test
    pt_clf_exp_test(
        log_dir = args.log_dir,
        skip_pt = args.skip_pt,
        ft_ngenes = args.ft_ngenes,
        seed = args.seed,
        dataloader_worker = args.dataloader_worker,
        token_dict_path = os.path.join(args.data_dir, "gene_dict/token_dict.json.gz"),
        pt_config_path = os.path.join(args.data_dir, "config/mm10.pt.sample.json"),
        pt_data_path = os.path.join(args.data_dir, "sample/mm10.100sample.h5ad"),
        pt_modalities = ["X", "pan_promoter"],
        ft_config_path = os.path.join(args.data_dir, "config/tiny.adapter.clf.json"),
        ft_data_path = os.path.join(args.data_dir, "sample/Tbx6WT.h5ad"),
        ft_modalities = ["X"],
        ft_label_key = "cell_state",
        ft_test_fraction = args.ft_test_fraction,
        ft_valid_fraction = args.ft_valid_fraction,
        ft_stratified_test = args.ft_stratified_test,
        ft_stratified_valid = args.ft_stratified_valid,
        accelerator = args.accelerator,
    )
