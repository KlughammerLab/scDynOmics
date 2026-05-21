#!/usr/bin/env python3
"""
Tools for testing scDynOmics

author: jy
"""
import os
import logging


log = logging.getLogger(__name__)


def get_ckpt_path(log_dir:str, ckpt_name:str = None) -> str:
    lightning_logs = os.path.join(log_dir, "lightning_logs/")
    version = sorted(os.listdir(lightning_logs))[-1]
    ckpt_folder = os.path.join(lightning_logs, version, "checkpoints/")

    # If ckpt_name is not provided, use the only checkpoint in the folder
    if ckpt_name is None:
        if len(os.listdir(ckpt_folder)) == 1:
            ckpt_name = os.listdir(ckpt_folder)[0]
        elif len(os.listdir(ckpt_folder)) == 0:
            raise FileNotFoundError(f"No checkpoint found in {ckpt_folder}")
        elif "last.ckpt" in os.listdir(ckpt_folder):
            ckpt_name = "last.ckpt"
            log.warning(f"Multiple checkpoints found in {ckpt_folder}, assuming {ckpt_name}")
        else:
            raise FileNotFoundError(
                f"Please specify a checkpoint name," +
                f" multiple checkpoints found in {ckpt_folder}: {os.listdir(ckpt_folder)}"
                )
    return os.path.join(ckpt_folder, ckpt_name)
