#!/usr/bin/env python3
"""
Pytorch lightning trainer associated utilities
"""
import torch
import warnings
import pytorch_lightning as pl


def set_accelerator(accelerator:str = "auto"):
    """
    Set the accelerator based on the input string and the availability of devices.

    Parameters:
        **accelerator**: ``str``
            The accelerator to be used for training.
            It can be "auto", "cuda", "mps", or "cpu".

    Returns: ``str``
        The accelerator to be passed to the trainer.
    """
    if accelerator is None or accelerator == "auto":
        if torch.cuda.is_available():
            return "cuda"
        elif torch.backends.mps.is_available():
            return "mps"
        else:
            return "cpu"
    return accelerator

def make_callbacks(config):
    """
    Make callbacks based on the config file.
    The callback class must be in pytorch_lightning.callbacks
    and the name must be the same as the one in the config file.

    Parameters:
        **config**: ``dict``
            The config file loaded as a dictionary.

    Returns: ``list``
        A list of callbacks to be passed to the trainer.
    """
    # Init trainer
    callbacks = []
    for callback_name in config["callback_hparams"]:
        callback_class = getattr(pl.callbacks, callback_name)
        callbacks.append(
            callback_class(**config["callback_hparams"][callback_name])
        )
    return callbacks


def cal_accum_grad_batches(config, ndevices):
    """
    Calculate the gradient accumulation batches
    based on the config file and the number of devices.

    Parameters:
        **config**: ``dict``
            The config file loaded as a dictionary.
        **ndevices**: ``int``
            The number of devices used for training.

    Returns: ``int``
        The number of gradient accumulation batches to be passed to the trainer.
    """
    _hp = config["dataloader_hparams"]
    _ndevices = max(1, ndevices)
    answer = _hp["total_batch_size"] / (_hp["batch_per_device"] * _ndevices)
    if not answer.is_integer():
        warnings.warn(
            f"Gradient accumulation batches is not an integer: {answer}. "
            f"Setting it to {int(answer)}."
        )
    return int(answer)
