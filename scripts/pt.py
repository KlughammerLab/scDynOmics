#!/usr/bin/env python3
"""
Pretraining script
"""
import logging
import torch
import argparse
from scdynomics.pt.pipeline import bimodal as bimodal_pt


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)



if __name__ == "__main__":
    # Take arguments from command line
    argparser = argparse.ArgumentParser()
    argparser.add_argument(
        "--data_corpus_path",
        type=str,
        default="../data/sample/mm10.100sample.h5ad"
    )
    argparser.add_argument("--mod1_layer", type=str, default="X")
    argparser.add_argument("--mod2_layer", type=str, default="pan_promoter")
    argparser.add_argument("--valid_fraction", type=float, default=0.001) 
    argparser.add_argument("--dataloader_worker", type=int, default=10)
    argparser.add_argument("--pretrainer_ckpt", type=str, default=None)
    argparser.add_argument(
        "--config_path",
        type=str,
        default="../data/configs/mm10/pt.json"
    )
    argparser.add_argument(
        "--token_dict_path",
        type=str,
        default="../data/gene_dict/token_dict.json.gz"
    )
    argparser.add_argument("--default_root_dir", type=str, default="../logs")
    argparser.add_argument("--seed", type=int, default=42)
    argparser.add_argument("--accelerator", type=str, default=None)
    args = argparser.parse_args()

    # Run pretraining
    bimodal_pt(
        config_path = args.config_path,
        data_corpus_path = args.data_corpus_path,
        mod1_layer = args.mod1_layer,
        mod2_layer = args.mod2_layer,
        valid_fraction = args.valid_fraction,
        dataloader_worker = args.dataloader_worker,
        pretrainer_ckpt = args.pretrainer_ckpt,
        token_dict_path = args.token_dict_path,
        default_root_dir = args.default_root_dir,
        seed = args.seed,
        accelerator = args.accelerator,
        ndevices = torch.cuda.device_count()
    )
    