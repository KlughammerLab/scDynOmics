#!/usr/bin/env python3
"""
Explaination with fine-tuned classifier script
"""
import logging
import torch
import argparse
from scdynomics.ft.pipeline import clf_explain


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
    argparser.add_argument("--dataloader_workers", type=int, default=10)
    argparser.add_argument(
        "--token_dict_path",
        type=str,
        default="../data/gene_dict/token_dict.json.gz"
    )
    argparser.add_argument("--base_model_ckpt", type=str, default=None)
    argparser.add_argument("--tuned_model_ckpt", type=str, default=None)
    argparser.add_argument("--explain_sample_limit", type=int, default=None)
    argparser.add_argument("--sample_method", type=str, default='top')
    argparser.add_argument("--explain_batch_size", type=int, default=1)
    argparser.add_argument("--explain_step", type=int, default=100)
    argparser.add_argument("--outpath", type=str, default=None)
    argparser.add_argument("--accelerator", type=str, default="auto")
    argparser.add_argument("--seed", type=int, default=42)
    args = argparser.parse_args()

    # Run the explanation
    explain_result = clf_explain(
        clf_adata_path = args.clf_adata_path,
        mod1_layer = args.mod1_layer,
        mod2_layer = args.mod2_layer,
        dataloader_worker = args.dataloader_workers,
        token_dict_path = args.token_dict_path,
        base_model_ckpt = args.base_model_ckpt,
        tuned_model_ckpt = args.tuned_model_ckpt,
        explain_sample_limit = args.explain_sample_limit,
        sample_method= args.sample_method,
        explain_batch_size = args.explain_batch_size,
        explain_step = args.explain_step,
        outpath = args.outpath,
        accelerator = args.accelerator,
        seed = args.seed,
    )