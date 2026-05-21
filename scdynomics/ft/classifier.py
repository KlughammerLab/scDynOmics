#!/usr/bin/env python3
"""
Fine tuning modules into classifier

author: jy
"""
import time
import logging
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pytorch_lightning as pl
from torchmetrics import ConfusionMatrix
from torchmetrics import Accuracy, F1Score, AUROC
from scdynomics.building_blocks import (
    configure_optimizers as config_optim,
    Clf_Explainer,
)
from .encoder import FT_Encoder
from scdynomics.utils import l1_normalize


log = logging.getLogger(__name__)




class FT_MLP_Classifier(pl.LightningModule):
    """
    Supervised Classification Tuner Using MLP Modules over a foundation model.

    Connects an underlying FT_Encoder to a flexible Multi-Layer Perceptron (MLP) 
    decision head. Integrates capabilities for robust downstream cellular classification 
    tasks and includes methods for interpretability analysis.
    """
    def __init__(self,
                 base_model = None,
                 unfreeze_embedder:bool = True,
                 unfreeze_embedder_target:str = "sgt",
                 lora_type:str = "adapter",
                 shortcut_type:str = None,
                 pre_block_num:int = None,
                 lora_latent_dim:int = 512,
                 lora_dropout:float = 0.0,
                 lora_bias:bool = False,
                 lora_activation:str='relu',
                 loss_reduction:str = "mean",
                 pool_method:str = None,
                 pool_attn_hidden:int = 32,
                 pool_out_size:int = 1,
                 n_decision_layers:int = 3,
                 decision_res_connect:bool = False,
                 decision_dropout:float = 0.1,
                 decision_hidden_dim:int = 512,
                 n_classes:int = 2,

                 optimizer:str = "adamw",
                 weight_decay:float=0.001,
                 betas=(0.9, 0.98),
                 momentum:float=0.9,
                 learning_rate:float=1e-4,
                 scheduler:str = "cosine",
                 sch_warmpup_epochs:int=None,
                 sch_warmpup_factor:float=1,
                 sch_T_0:int = 20,
                 sch_T_mult:int = 2,
                 min_lr:float = 2e-6,
                 total_steps:int = 1,
                 steps_per_epoch:int = 1,
                 
                 record_grad_norm:bool = False,
                 **kwargs
                 ):
        """
        Parameters:
            **base_model**: ``Masked_Pretrainer`` (default: ``None``)
                The pre-trained foundation model containing tokens and embedding logic.

            **unfreeze_embedder**: ``bool`` (default: ``True``)
                Whether to unfreeze the initial embedding layers.
            
            **unfreeze_embedder_target**: ``str`` (default: ``"sgt"``)
                Which sub-embedding to unfreeze: ``"sgt"`` (gene-token / position embedding),
                ``"val"`` (value-bin embedding),
                or ``"all"``.

            **lora_type**: ``str`` (default: ``"adapter"``)
                The PEFT architecture to apply within the FT_Encoder ("adapter", "lora").

            **shortcut_type**: ``str`` (default: ``None``)
                Type of shortcut connection.

            **pre_block_num**: ``int`` (default: ``None``)
                Number of initial blocks configured.

            **lora_latent_dim**: ``int`` (default: ``512``)
                The rank dimension for the PEFT matrices.

            **lora_dropout**: ``float`` (default: ``0.0``)
                Dropout rate for LoRA.

            **lora_bias**: ``bool`` (default: ``False``)
                Whether to enable bias training in LoRA.

            **lora_activation**: ``str`` (default: ``'relu'``)
                Activation function for the LoRA adaptation.

            **loss_reduction**: ``str`` (default: ``"mean"``)
                Defines the reduction method for CrossEntropyLoss.

            **pool_method**: ``str`` (default: ``None``)
                Pooling method for sequence representations.

            **pool_attn_hidden**: ``int`` (default: ``32``)
                Internal MLP dimension for attention pooling.

            **pool_out_size**: ``int`` (default: ``1``)
                Size of the pooled output.

            **n_decision_layers**: ``int`` (default: ``3``)
                Total number of sequential MLP blocks in the classification head.

            **decision_res_connect**: ``bool`` (default: ``False``)
                If True, adds residual connections between internal MLP layers.

            **decision_dropout**: ``float`` (default: ``0.1``)
                Dropout rate applied within the decision layers.

            **decision_hidden_dim**: ``int`` (default: ``512``)
                Feature dimension size of the internal decision MLP layers.

            **n_classes**: ``int`` (default: ``2``)
                The number of output classes for the prediction task.

            **optimizer**: ``str`` (default: ``"adamw"``)
                Optimizer to use for training.

            **weight_decay**: ``float`` (default: ``0.001``)
                Weight decay for the optimizer.

            **betas**: ``tuple`` (default: ``(0.9, 0.98)``)
                Beta parameters for AdamW.

            **momentum**: ``float`` (default: ``0.9``)
                Momentum for optimization.

            **learning_rate**: ``float`` (default: ``1e-4``)
                Learning rate for the optimizer.

            **scheduler**: ``str`` (default: ``"cosine"``)
                Type of learning rate scheduler to use.

            **sch_warmpup_epochs**: ``int`` (default: ``None``)
                Epochs to warm up the learning rate.

            **sch_warmpup_factor**: ``float`` (default: ``1.0``)
                Factor for warming up the learning rate.

            **sch_T_0**: ``int`` (default: ``20``)
                Number of iterations for the first restart in scheduler.

            **sch_T_mult**: ``int`` (default: ``2``)
                Multiplier for restarts in scheduler.

            **min_lr**: ``float`` (default: ``2e-6``)
                Minimum learning rate.

            **total_steps**: ``int`` (default: ``1``)
                Total steps for scheduling.

            **steps_per_epoch**: ``int`` (default: ``1``)
                Steps per epoch for scheduling.

            **record_grad_norm**: ``bool`` (default: ``False``)
                If True, logs the gradient norm during training.

            **kwargs**: ``dict``
                Additional optimization and scheduling arguments.
        """
        # Save the hyperparameters
        super().__init__()# **base_model.hparams)
        self.save_hyperparameters(ignore=["base_model",])
        self._explaining = False
        self.explainer = None
        
        # Set training mode
        self.train_mode = base_model.hparams.train_mode

        # Init the preprocessing layers
        self.ft_encoder = FT_Encoder(
            base_model = base_model,
            unfreeze_embedder = unfreeze_embedder,
            unfreeze_embedder_target = unfreeze_embedder_target,
            lora_type = lora_type,
            shortcut_type = shortcut_type,
            pre_block_num = pre_block_num,
            lora_latent_dim = lora_latent_dim,
            lora_dropout = lora_dropout,
            lora_bias = lora_bias,
            lora_activation = lora_activation,
            pool_method = pool_method,
            pool_attn_hidden = pool_attn_hidden,
            pool_out_size = pool_out_size,
        )

        # init the decision layer set
        assert n_decision_layers >= 1
        self.decision = [nn.Flatten(),]
        if n_decision_layers == 1:
            self.decision.append(
                nn.Linear(self.ft_encoder.output_dim,n_classes)
            )
        else:
            self.decision += self._make_block(
                self.ft_encoder.output_dim,
                decision_hidden_dim,
                decision_dropout,
            )
            if n_decision_layers > 2:
                for i in range(n_decision_layers - 2):
                    self.decision += self._make_block(
                        decision_hidden_dim,
                        decision_hidden_dim,
                        decision_dropout,
                    )
            self.decision.append(nn.Linear(decision_hidden_dim, n_classes))
        self.decision = nn.Sequential(*self.decision)

        # Set the loss function and metrics
        self.criterion = nn.CrossEntropyLoss(reduction = loss_reduction,)
        self.accuracy = Accuracy(num_classes=n_classes, task='multiclass')
        self.f1 = F1Score(
            num_classes=n_classes,
            task='multiclass',
            average='macro'
        )
        self.auroc = AUROC(
            num_classes=n_classes,
            task='multiclass',
            average='macro'
        )

    def _make_block(self, in_dim, out_dim, dropout, inplace:bool = False):
        """
        Make a block of MLP components including Linear, LayerNorm, ReLU, and Dropout.

        Parameters:
            **in_dim**: ``int``
                Input dimension size.
            
            **out_dim**: ``int``
                Output dimension size.
            
            **dropout**: ``float``
                Dropout probability.
            
            **inplace**: ``bool`` (default: ``False``)
                If True, performs the ReLU operation in-place.

        Returns: ``list``
            A list of instantiated PyTorch nn.Module layers.
        """
        return [
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=inplace),
            nn.Dropout(dropout),
        ]

    def forward(self, x, **kwargs):
        out = self.ft_encoder(x, explaining=self._explaining)

        # Decision layers
        counter = 0
        for dl in self.decision:
            if self.hparams.decision_res_connect and isinstance(dl, nn.Linear):
                # No residual connection for the first layer and the last layer
                if  counter != 0 and \
                    counter != self.hparams.n_decision_layers - 1:
                    out = out + dl(out)
                else:
                    out = dl(out)
                counter += 1
            # Other layers
            else:
                out = dl(out)
            
        return out
    
    def predict(self, x, y = None, return_np:bool = True):
        """
        Predict the class probabilities of the input data.

        Parameters:
            **x**: ``torch.Tensor``
                Input data tensor.
            
            **y**: ``torch.Tensor`` (default: ``None``)
                True labels (unused in prediction, kept for API compatibility).
            
            **return_np**: ``bool`` (default: ``True``)
                If True, returns a numpy array instead of a PyTorch tensor.

        Returns: ``np.ndarray`` or ``torch.Tensor``
            The softmax normalized prediction probabilities.
        """
        self.eval()
        out = nn.functional.softmax(self(x), dim=-1)
        if return_np:
            return out.detach().cpu().numpy()
        else:
            return out.detach()

    def configure_optimizers(self):
        """
        Create the optimizer and the training schedule.

        Returns: ``dict``
            A dictionary containing the optimizer and scheduler configuration.
        """
        return config_optim(
            named_parameters = self.named_parameters(),
            **self.hparams
        )

    def training_step(self, batch, batch_idx:int = None):
        """
        Defines the training loop logic.

        Parameters:
            **batch**: ``tuple``
                A tuple containing (x, y) where x is the input data and y is the target labels.
            
            **batch_idx**: ``int`` (default: ``None``)
                The index of the current batch.

        Returns: ``torch.Tensor``
            The computed CrossEntropy loss for the batch.
        """
        # Calculate the gradient norm

        # training_step defines the train loop.
        self.train()
        x, y = batch
        loss = self.criterion(self(x), y)

        # Init the log dict
        log_dict = {
            "train.loss": loss,
        }

        # Log the loss and the gradient norm
        if self.hparams.record_grad_norm:
            log_dict["train.grad_norm"] = self.cal_grad_norm()
        
        self.log_dict(log_dict, sync_dist=True, prog_bar=True)

        return loss
   
    def validation_step(self, batch, batch_idx:int = None):
        """
        Validation loop logic.
        Metrics: loss, accuracy, f1, auroc

        Parameters:
            **batch**: ``tuple``
                A tuple containing (x, y).
            
            **batch_idx**: ``int`` (default: ``None``)
                The index of the current batch.
        """
        self.eval()
        x, y = batch
        prediction = self(x)
        loss = self.criterion(prediction, y)
        self.log_dict(
            {
                "vali.loss": loss,
                "vali.accuracy": self.accuracy(prediction, y),
                "vali.f1": self.f1(prediction, y),
                "vali.auroc": self.auroc(prediction, y)
            },
            sync_dist=True,
            prog_bar=True
        )
        return

    def test_step(self, batch, batch_idx:int = None):
        """
        Testing loop logic.
        Metrics: loss, accuracy, f1, auroc

        Parameters:
            **batch**: ``tuple``
                A tuple containing (x, y).
            
            **batch_idx**: ``int`` (default: ``None``)
                The index of the current batch.
        """
        self.eval()
        x, y = batch
        prediction = self(x)
        loss = self.criterion(prediction, y)
        self.log_dict(
            {
                "test.loss": loss,
                "test.accuracy": self.accuracy(prediction, y),
                "test.f1": self.f1(prediction, y),
                "test.auroc": self.auroc(prediction, y)
            },
            sync_dist=True,
            prog_bar=True
        )
        return
    
    @torch.no_grad()
    def get_init_embedding(self, x,):
        """
        Retrieve the initial token embeddings prior to processing through the encoder.

        Parameters:
            **x**: ``torch.Tensor``
                The input tensor to embed.

        Returns: ``torch.Tensor``
            The detached embedded tensor.
        """
        self.eval()
        return self.ft_encoder.get_init_embedding(x).detach()

    @torch.no_grad()
    def cal_grad_norm(self,) -> float:
        """
        Calculate the gradient norm across all model parameters.

        Returns: ``float``
            The scalar value of the calculated gradient norm.
        """
        grad_norm = 0.0
        for p in self.parameters():
            if p.grad is None or p.requires_grad == False:
                continue
            grad_norm += torch.abs(p.grad.data.norm(2)).item()
        return grad_norm
    
    def explaining(self, mode:bool = True):
        """
        Set model to explaining mode.

        Parameters:
            **mode**: ``bool`` (default: ``True``)
                If True, activates explaining mode and unfreezes the base model.
        """
        self._explaining = mode
        self.ft_encoder.encoder.unfreeze_base_model(mode)

        # Set back the LoRA mode
        if mode == False and self.ft_encoder.encoder.lora_mode == "hot":
            self.ft_encoder.encoder.unfreeze_base_model(False)
        return
    
    def explain(self,
                dataset = None,
                exp_batch_size:int = 5,
                sample_limit:int = None,
                sample_method:str = 'top',
                n_dataloader_workers:int = 10,
                device:str = "cuda",
                precision:str = "medium",
                explain_method:str = 'gausslegendre',
                explain_step:int = 50,
                verbose:bool = False,
                ):
        """
        Explain a binary classifier model.

        Parameters:
            **dataset**: ``Dataset`` (default: ``None``)
                The evaluation dataset used for explanation.
            
            **exp_batch_size**: ``int`` (default: ``5``)
                Batch size to use during explanation inference.
            
            **sample_limit**: ``int`` (default: ``None``)
                Maximum number of samples to evaluate per class.
            
            **sample_method**: ``str`` (default: ``'top'``)
                Method used to subsample the dataset for explanation.
            
            **n_dataloader_workers**: ``int`` (default: ``10``)
                Number of workers used in the explanation DataLoader.
            
            **device**: ``str`` (default: ``"cuda"``)
                The computing device to utilize.
            
            **precision**: ``str`` (default: ``"medium"``)
                Tensor precision setting.
            
            **explain_method**: ``str`` (default: ``'gausslegendre'``)
                The approximation method for Integrated Gradients.
            
            **explain_step**: ``int`` (default: ``50``)
                The number of steps used in the IG approximation.
            
            **verbose**: ``bool`` (default: ``False``)
                If True, prints progress and duration logs.

        Returns: ``pd.DataFrame``
            A Pandas DataFrame containing the calculated feature attribution scores and standard deviations per class, indexed by features.
        """
        n_class = len(dataset.label_dict) \
            if dataset.label_dict is not None else self.hparams.n_classes
        
        # Set the explainer object
        clf_explainer = Clf_Explainer(
            model = self,
            dataset = dataset,
            exp_batch_size = exp_batch_size,
            n_dataloader_workers = n_dataloader_workers,
            device = device,
            precision = precision,
            explain_method = explain_method,
            explain_step = explain_step,
            verbose = verbose,
        )

        # Explaine each class
        explain_means = list()
        explain_stds = list()
        for i in range(n_class):
            if verbose:
                log.info(f'Launching Class {i} Explanation...')
                start = time.time()
            dataloader = clf_explainer.stratify_dataset(
                class_index=i,
                sample_limit=sample_limit,
                sample_method=sample_method
            )
            
            self.explaining(mode=True)
            exp_mean, exp_std = clf_explainer(i, dataloader=dataloader)
            self.explaining(mode=False)
            
            # Sanity check
            # Check for NaN values and invalid result if found any
            if exp_mean is None or torch.all(torch.isnan(exp_mean) == True):
                exp_mean = torch.zeros(len(dataset.features))
            if exp_std is None or torch.all(torch.isnan(exp_std) == True):
                exp_std = torch.zeros(len(dataset.features))

            # L1 normalization
            explain_means.append(l1_normalize(exp_mean))
            explain_stds.append(l1_normalize(exp_std))
            
            if verbose:
                duration = (time.time() - start) / 60
                log.info(f'Class {i} Explanation Done: {duration:.2f} minutes')

        explain_means = np.array([x.cpu().numpy() for x in explain_means])
        explain_stds = np.array([x.cpu().numpy() for x in explain_stds])

        # Get the specificity
        backgrounds = np.zeros_like(explain_means)
        for ind, exp in enumerate(explain_means):
            # Take all other arrays except the current index
            # set the background to the maximum value across all other arrays

            # NOTE: This is very aggressive
            # We might use np.mean or np.median instead if that is better
            backgrounds[ind] = np.max(np.delete(explain_means, ind, axis=0), axis=0)

        for ind, exp in enumerate(explain_means):
            explain_means[ind] = exp - backgrounds[ind]
    
        df = pd.DataFrame(
            {
                key: value
                for ind in range(n_class)
                for key, value in [
                    (f'Class_{ind}_Scores', explain_means[ind]),
                    (f'Class_{ind}_Std', explain_stds[ind])
                ]
            },
            index = dataset.features
        )
        return df

    @torch.no_grad()
    def get_confmat(self, dataloader):
        r"""
        Make a confusion matrix based on the given dataloader.

        Parameters:
            **dataloader**: ``DataLoader``
                The PyTorch DataLoader providing the evaluation samples.

        Returns: ``ConfusionMatrix``
            A torchmetrics ConfusionMatrix object populated with the predictions against true labels.
        """
        # Get the predictions and the labels
        all_preds = []
        all_labels = []
        for batch in dataloader:
            x, y = batch
            out = self(x.to(self.device))   
            preds = torch.argmax(out, dim=-1)
            all_preds.append(preds)
            all_labels.append(y)
        preds = torch.cat(all_preds)
        y = torch.cat(all_labels)
        
        # Calculate the confusion matrix
        n_class = len(dataloader.dataset.label_dict)
        confmat = ConfusionMatrix(
            num_classes=n_class,
            task="multiclass"
        )
        confmat.update(preds.to("cpu"), y.to("cpu"))
        return confmat
    