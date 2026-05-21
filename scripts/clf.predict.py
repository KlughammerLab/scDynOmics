#!/usr/bin/env python3
"""
Prediction with fine-tuned classifier script
"""
import logging
import torch
import argparse
from scdynomics import ft_clf_predict


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(name)s %(levelname)s: %(message)s",
)



if __name__ == "__main__":
    # Take arguments from command line
    argparser = argparse.ArgumentParser()
    argparser.add_argument("--clf_adata_path", type=str, default=None)
    argparser.add_argument("--mod1_layer", type=str, default="X")
    argparser.add_argument("--mod2_layer", type=str, default=None)
    argparser.add_argument("--obs_label", type=str, default=None)
    argparser.add_argument("--label_dict_path", type=str, default=None)
    argparser.add_argument(
        "--token_dict_path",
        type=str,
        default="../data/gene_dict/token_dict.json.gz"
    )
    argparser.add_argument("--base_model_ckpt", type=str, default=None)
    argparser.add_argument("--tuned_model_ckpt", type=str, default=None)
    argparser.add_argument("--outpath", type=str, default="./predict_ko/")
    argparser.add_argument("--seed", type=int, default=42)
    argparser.add_argument("--accelerator", type=str, default=None)
    args = argparser.parse_args()
    
    # Run prediction
    ft_clf_predict(
        clf_adata_path=args.clf_adata_path,
        mod1_layer=args.mod1_layer,
        mod2_layer=args.mod2_layer,
        obs_label=args.obs_label,
        label_dict_path=args.label_dict_path,
        token_dict_path=args.token_dict_path,
        base_model_ckpt=args.base_model_ckpt,
        tuned_model_ckpt=args.tuned_model_ckpt,
        outpath=args.outpath,
        accelerator=args.accelerator,
        seed=args.seed,
    )