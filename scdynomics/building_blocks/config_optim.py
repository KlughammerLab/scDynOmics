#!/usr/bin/env python3
"""
Basic building blocks

author: jy
"""
from typing import Iterable, Tuple
from torch.nn import Parameter
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CyclicLR



def configure_optimizers(named_parameters: Iterable[Tuple[str, Parameter]],
                         optimizer: str = "adamw", 
                         learning_rate: float = 1e-4,
                         weight_decay: float = 0.001,
                         betas: tuple = (0.9, 0.999),
                         momentum: float = 0.9,
                         scheduler: str = "cosine", 
                         sch_warmpup_epochs: int = None,
                         sch_warmpup_factor: float = 0.1, # Usually 0.1 or smaller for LinearLR
                         sch_T_0: int = 20,
                         sch_T_mult: int = 2,
                         min_lr: float = 2e-6,
                         total_steps: int = 0,
                         steps_per_epoch: int = 0,
                         **kwargs
                         ):
    """
    Create the optimizer and the training schedule:
    """
    # Handle the per-param weight decay
    params_decay = dict()
    params_nodecay = dict()
    no_decay = [".norm", ".bias"]

    for name, param in named_parameters:
        if not any(nd in name for nd in no_decay):
            params_decay[name] = param
        else:
            params_nodecay[name] = param

    optim_groups = [
        {
            "params": list(params_decay.values()),
            "weight_decay": weight_decay
        },
        {
            "params": list(params_nodecay.values()),
            "weight_decay": 0.0
        },
    ]

    # Set the optimizer
    if optimizer == "adamw":
        optimizer = AdamW(optim_groups, lr=learning_rate, betas=betas)
    elif optimizer == "sgd":
        optimizer = SGD(optim_groups, lr=learning_rate, momentum=momentum)
    else:
        raise ValueError("Invalid Optimizer")
    
    # Set the learning rate scheduler
    interval = "epoch" 

    if scheduler == "onecycle":
        if total_steps <= 0:
            raise ValueError("total_steps must be > 0 for OneCycleLR")
        lr_scheduler = OneCycleLR(
            optimizer,
            max_lr=learning_rate,
            total_steps=total_steps,
        )
        interval = "step" # OneCycle must update every batch
        sch_warmpup_epochs = None # Disable manual warmup for OneCycle
    
    elif scheduler == "cyclic":
        lr_scheduler = CyclicLR(
            optimizer,
            base_lr=min_lr,
            max_lr=learning_rate,
            step_size_up=steps_per_epoch // 2,
            step_size_down=steps_per_epoch // 2,
        )
        interval = "step" # CyclicLR must update every batch
        sch_warmpup_epochs = None # Disable manual warmup for Cyclic
        
    elif scheduler == "cosine":
        lr_scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=sch_T_0,
            T_mult=sch_T_mult,
            eta_min=min_lr,
        )
    elif scheduler == "none" or scheduler is None:
        lr_scheduler = None
    else:
        raise ValueError(f"Invalid Learning Rate Scheduler: {scheduler}")

    # Handle Warmup Chaining ---
    if sch_warmpup_epochs is not None and sch_warmpup_epochs > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=sch_warmpup_factor,
            total_iters=sch_warmpup_epochs
        )
        
        if lr_scheduler is not None:
            lr_scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup_scheduler, lr_scheduler],
                milestones=[sch_warmpup_epochs]
            )
        else:
            lr_scheduler = warmup_scheduler

    #  Return in PyTorch Lightning Format
    if lr_scheduler is None:
        return [optimizer]
    else:
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": lr_scheduler,
                "interval": interval,
                "frequency": 1,
            },
        }