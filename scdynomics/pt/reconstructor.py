#!/usr/bin/env python3
"""
Pretrainer by masked modeling

author: jy
"""
import logging
import torch
import torch.nn as nn
import pandas as pd
import pytorch_lightning as pl
import scdynomics.utils.json as JSON
from scdynomics.building_blocks import (
    Input_Dropout,
    Encoder,
    configure_optimizers,
)
from scdynomics.embed import Genome_Embedder, Value_Binning


log = logging.getLogger(__name__)



class Masked_Pretrainer(pl.LightningModule):
    """
    Pretrainer module with input masking and reconstruction for self-supervised learning.

    This core PyTorch Lightning module implements input masking and relies on the model 
    to reconstruct either full floating-point values or binned values, driving the 
    foundation model to learn robust gene representations and multiomics dynamics.
    """
    def __init__(self,
                 attention:str = "linformer",
                 train_mode:str = "float",
                 species:str = 'mm10',
                 multispecies:bool = False,
                 token_dict:dict = None,
                 input_drop_prob:float = 0.0,
                 input_mod:int = 2,
                 value_bins:int = 15,
                 binning_factor:int = 1,
                 embed_dim:int = 1,
                 dim_key:int = None,
                 dim_value:int = None,
                 attn_dropout: float = 0.0,
                 causal: bool = False,
                 projection_len:int = None,
                 num_heads:int = 1,
                 dim_feedforward:int = 512,
                 dropout_prob:float = 0.0,
                 bias:bool = True,
                 glu:bool = False,
                 layer_norm_eps:float = 1e-5,
                 use_rotary_embeddings:bool = False,
                 num_layers:int = 1,

                 # pool layer may not be suitable
                 pool_method:str = None,
                 pool_out_size:int = 1,

                 # training parameters
                 loss_reduction:str = "mean",
                 optimizer:str = "adamw",
                 weight_decay:float=0.01,
                 betas=(0.9, 0.999),
                 momentum:float=0.9,
                 learning_rate:float=1e-4,
                 sch_warmpup_epochs:int=None,
                 sch_warmpup_factor:float=1,
                 sch_T_0:int = 20,
                 sch_T_mult:int = 2,
                 min_lr:float = 2e-6,
                 total_steps:int = 0,
                 steps_per_epoch:int = 0,
                 
                 record_grad_norm:bool = False,
                 **kwargs
                 ):
        """
        Parameters:
            **attention**: ``str`` (default: ``"linformer"``)
                Type of attention mechanism to use ("linformer", "tf", "scaled_dot_product").

            **train_mode**: ``str`` (default: ``"float"``)
                Training reconstruction mode ("float" for continuous, "bin" for cross-entropy).

            **species**: ``str`` (default: ``'mm10'``)
                Species token dictionary to train on (e.g., 'mm10', 'hg38').

            **multispecies**: ``bool`` (default: ``False``)
                Whether to train on multi-species tokens.

            **token_dict**: ``dict`` (default: ``None``)
                Dictionary containing token mappings.

            **input_drop_prob**: ``float`` (default: ``0.0``)
                Probability of dropping input elements for masking.

            **input_mod**: ``int`` (default: ``2``)
                Number of input modalities.

            **value_bins**: ``int`` (default: ``15``)
                Number of value bins for the embedding.

            **binning_factor**: ``int`` (default: ``1``)
                Factor for value binning.

            **embed_dim**: ``int`` (default: ``1``)
                Dimension of the embedding.

            **dim_key**: ``int`` (default: ``None``)
                Dimension size of the key projections in attention.

            **dim_value**: ``int`` (default: ``None``)
                Dimension size of the value projections in attention.

            **attn_dropout**: ``float`` (default: ``0.0``)
                Dropout probability applied specifically to attention weights.

            **causal**: ``bool`` (default: ``False``)
                If True, applies a causal mask to the attention layer.

            **projection_len**: ``int`` (default: ``None``)
                Projection length used in Linformer attention.

            **num_heads**: ``int`` (default: ``1``)
                Number of attention heads.

            **dim_feedforward**: ``int`` (default: ``512``)
                Hidden dimension size of the feedforward network.

            **dropout_prob**: ``float`` (default: ``0.0``)
                Dropout probability for the feedforward network.

            **bias**: ``bool`` (default: ``True``)
                If True, enables bias in linear layers.

            **glu**: ``bool`` (default: ``False``)
                If True, utilizes Gated Linear Units in the feedforward network.

            **layer_norm_eps**: ``float`` (default: ``1e-5``)
                Epsilon value for Layer Normalization.

            **use_rotary_embeddings**: ``bool`` (default: ``False``)
                If True, utilizes Rotary Position Embeddings (RoPE).

            **num_layers**: ``int`` (default: ``1``)
                Number of consecutive encoder blocks.

            **pool_method**: ``str`` (default: ``None``)
                Method for pooling sequence embeddings ("avg", "max", "dense").

            **pool_out_size**: ``int`` (default: ``1``)
                Output size for the pooling layer.

            **loss_reduction**: ``str`` (default: ``"mean"``)
                Specifies the reduction to apply to the output loss.

            **optimizer**: ``str`` (default: ``"adamw"``)
                Optimizer to use (e.g., "adamw").

            **weight_decay**: ``float`` (default: ``0.01``)
                Weight decay (L2 penalty) for the optimizer.

            **betas**: ``tuple`` (default: ``(0.9, 0.999)``)
                Beta coefficients for AdamW.

            **momentum**: ``float`` (default: ``0.9``)
                Momentum factor for applicable optimizers.

            **learning_rate**: ``float`` (default: ``1e-4``)
                Base learning rate for training.

            **sch_warmpup_epochs**: ``int`` (default: ``None``)
                Number of epochs to linearly warm up the learning rate.

            **sch_warmpup_factor**: ``float`` (default: ``1.0``)
                Multiplier for the learning rate warmup.

            **sch_T_0**: ``int`` (default: ``20``)
                Number of iterations for the first restart in CosineAnnealingWarmRestarts.

            **sch_T_mult**: ``int`` (default: ``2``)
                A factor increases Ti after a restart in CosineAnnealingWarmRestarts.

            **min_lr**: ``float`` (default: ``2e-6``)
                Minimum learning rate boundary for the scheduler.

            **total_steps**: ``int`` (default: ``0``)
                Total number of training steps for OneCycleLR.

            **steps_per_epoch**: ``int`` (default: ``0``)
                Steps per epoch for scheduling calculations.

            **record_grad_norm**: ``bool`` (default: ``False``)
                If True, calculates and logs the gradient norm during training.

            **kwargs**: ``dict``
                Additional keyword arguments.
        """
        super().__init__()
        # Ignore num_layer first for config encoders and decoders differently
        self.save_hyperparameters(ignore=['token_dict'])

        # Set training mode
        self.train_mode = train_mode

        # Set the genome tokenizer, value binning, input dropout, and embedder
        n_tokens_to_embed = self.__init_tokens(
            token_dict = token_dict,
            species = species,
            multispecies = multispecies
        )
        self.hparams.seq_len = len(self.tokens)
        self.vbinnig = Value_Binning(
            n_reserved=len(token_dict['common']),
            binning_factor=binning_factor,
            max_nbin=value_bins,
        )
        self.input_dropout = Input_Dropout(
            input_drop_prob,
            val_zero_bin = len(token_dict['common']),
            mask_value = self.mask_token,
        )
        self.embedder = Genome_Embedder(
            n_tokens = n_tokens_to_embed,
            n_bins = value_bins,
            n_modalities = input_mod,
            embed_dim = embed_dim,
            padding_idx = token_dict['common']['<PAD>'],
        )

        # Set the encoder
        self.encoder = Encoder(
            input_dim = embed_dim,
            n_tf = self.n_tf,
            **self.hparams
        )
        
        # Set the representation pooling layer
        embed_dim = self.__init_repr_pool(
            embed_dim = embed_dim,
            pool_method = pool_method,
            pool_out_size = pool_out_size,
        )
        
        # Rreconstruction modules
        if self.train_mode == "float":
            # Reconstructing full float values
            self.rebuilder = nn.Sequential(*[
                nn.Linear(embed_dim, value_bins,),
                nn.GELU(),
                nn.Linear(value_bins, input_mod,),
                nn.ReLU(),
            ])
        
        elif self.train_mode == "bin":
            # Reconstructing to bins
            for i in range(input_mod):
                setattr(
                    self,
                    f"mod{i}_rebuilder",
                    nn.Linear(embed_dim, value_bins,)
                )

        # # Set the loss functions
        # self.rep_criterion = nn.HuberLoss(reduction = loss_reduction)

        # Reconstructing full float values
        if self.train_mode == "float":
            self.criterion = nn.HuberLoss(reduction = loss_reduction)
        # Reconstructing to bins
        elif self.train_mode == "bin":
            self.criterion = nn.CrossEntropyLoss(reduction = loss_reduction,)

        self.apply(self._init_weights)
        
    def forward(self, x, masking:bool = False, **kwargs) -> torch.Tensor:
        if self.training or masking:
            rep, input_mask = self.input_dropout(x,)
        else:
            rep = x
            input_mask = None
        # Get tokens based on species
        rep = self.embedder(rep, self.token_tensor)
        rep = self.encoder(rep,)
        rep = self.pool(rep)
        # Reconstructing full values
        if self.train_mode == "float":
            ans = torch.log1p(torch.abs(self.rebuilder(rep)))
            return ans, input_mask, rep
        # Reconstructing to bins
        elif self.train_mode == "bin":
            ans = [
                getattr(self, f"mod{i}_rebuilder")(rep)
                for i in range(self.hparams.input_mod)
            ]
            return ans, input_mask, rep
    
    def __init_tokens(self,
                      token_dict:dict,
                      species:str,
                      multispecies:bool = False
                      ) -> int:
        """
        Initialize the tokens to be used in the model.
        """
        # Set token dictionary and input tokens based on species
        self.mask_token = token_dict['common']['<MASK>']
        self.n_tf = token_dict['n_tf'][species]
        
        if multispecies:
            # Define tokens either for multi-species
            tokens = [int(v) for k,v in token_dict[species].items()]
            n_tokens_to_embed = len(token_dict['reverse'])
        else:
            # or not
            tokens = [i for i in range(len(token_dict[species]))]
            n_tokens_to_embed = len(tokens)

        # Set the input tokens
        self.tokens = pd.Series(
            tokens,
            index = list(token_dict[species].keys())
        )
        return n_tokens_to_embed

    def __init_repr_pool(self, embed_dim, pool_method, pool_out_size) -> int:
        """
        Initialize the representation pooling layer
        """
        # Pool layer
        self.pool = nn.Sequential()
        if pool_method == "avg":
            self.pool = nn.AdaptiveAvgPool1d(
                output_size = pool_out_size
            )
            embed_dim = pool_out_size
        elif pool_method == "max":
            self.pool = nn.AdaptiveMaxPool1d(
                output_size = pool_out_size,
                return_indices = False
            )
            embed_dim = pool_out_size
        elif pool_method == "dense":
            self.pool = nn.Linear(embed_dim, pool_out_size)
            embed_dim = pool_out_size
        elif pool_method is not None:
            raise ValueError(f"Invalid Pooling Method: {pool_method}")
        return embed_dim

    def __get_loss(self, batch, cal_full_loss:bool = False) -> tuple:
        """
        Get the masked loss
        """
        nbatch, nmod, nfea = batch.shape
        binned_x = self.vbinnig(batch)
        # # Get full genome, unmasked, representation
        # full_rep = self.encoder(self.embedder(binned_x, self.token_tensor),).detach()
        model_out, input_mask, masked_rep = self(binned_x, masking = True)

        # See what if we mask the input
        if self.train_mode == "float":
            if cal_full_loss:
                # Calculate full genome loss
                full_loss = self.__cal_full_genome_loss(batch, model_out,)
            else:
                full_loss = None

            # Calculate loss
            truth = batch.reshape((nbatch, nfea, nmod,)).to(model_out.dtype)

            # By masked values
            coords = torch.where(input_mask[:,0] == self.mask_token)
            masked_loss = self.criterion(model_out[coords], truth[coords],)

        elif self.train_mode == "bin":
            if cal_full_loss:
                full_loss = self.__cal_full_genome_loss(binned_x, model_out,)
            else:
                full_loss = None

            # By masked values
            masked_loss = 0
            coords = torch.where(input_mask[:,0] == self.mask_token)
            for i in range(self.hparams.input_mod):
                masked_loss += self.criterion(
                    model_out[i][coords],
                    binned_x[:,i,:][coords].long() - 2
                )
            masked_loss /= self.hparams.input_mod

        # Calculate representation loss
        # rep_loss = self.rep_criterion(rep, full_rep).clone().detach().item()

        return full_loss, masked_loss
    
    def __cal_full_genome_loss(self, input = None, out = None,) -> float:
        """
        Calculate the full genome loss
        """
        # Reconstruction to full values
        if self.train_mode == "float":
            nbatch, nmod, nfea = input.shape
            truth = input.reshape((nbatch, nfea, nmod,)).to(out.dtype)
            return self.criterion(out, truth)
        
        # Reconstruction to bins
        elif self.train_mode == "bin":
            dmodel = out[0].shape[-1]

            # Calculate loss
            loss = 0
            for i in range(self.hparams.input_mod):
                loss += self.criterion(
                    out[i].reshape(-1, dmodel),
                    input[:,i,:].reshape(-1,).long() - 2
                )
            return loss / self.hparams.input_mod
        else:
            raise ValueError("Invalid Full Genome Loss Calculation")

    def __partition_model(self, ens_ids:pd.Index,) -> pd.Index:
        r"""
        Partition the model linear projection matrices according to the provided gene panel.

        This mechanism scales down the transformer calculations so that the attention 
        mechanism only iterates over the tokens supplied in the gene panel instead of the 
        full coding-genome.

        Parameters:
            **ens_ids**: ``pd.Index``
                A pandas Index structure containing the Ensembl IDs that define the target panel.

        Returns: ``pd.Index``
            The resulting partitioned index containing the final aligned token set.
        """
        # No need to partition
        if ens_ids.equals(self.tokens.index):
            return self.tokens.index

        # Get the token panel of the query genes
        # referring to the species reference
        partition_panel = dict()
        n_tf = 0
        for gene in ens_ids:
            if gene in self.tokens:
                partition_panel[gene] = self.tokens.index.get_loc(gene)
                # Check if the gene is a TF by location in the token list
                if partition_panel[gene] < self.n_tf: n_tf += 1

        partition_panel = {
            k:int(v)
            for k, v in sorted(
                partition_panel.items(),
                key=lambda item: item[1],
                reverse=False
            )
        }

        # Get the token indexes
        full_partition_idx = list(partition_panel.values())
        self.tokens = pd.Series(
            self.tokens.iloc[full_partition_idx],
            index = list(partition_panel.keys())
        )
        self.embedder.n_tokens = len(full_partition_idx)
        self.hparams.seq_len = len(self.tokens)

        def __proj_param_partition(param, proj_tf):
            if param is None:
                return param
            elif proj_tf:
                return nn.Parameter(param[full_partition_idx[:n_tf]])
            else:
                return nn.Parameter(param[full_partition_idx])

        self.n_tf = n_tf
        for block in self.encoder.model:
            attn = block.multi_head_att
            attn.n_tf = n_tf
            attn.proj_k = __proj_param_partition(attn.proj_k, attn.proj_tf)
            attn.proj_v = __proj_param_partition(attn.proj_v, attn.proj_tf)
            if attn.proj_tf and hasattr(attn, "rand_indices"):
                attn.rand_indices = torch.arange(
                    n_tf, device=attn.rand_indices.device
                )
        return pd.Index(list(partition_panel.keys()))
    
    def __partition_modality(self, embed_modality:list,) -> None:
        r"""
        Partition or reorder the model value embedding based on specified modalities.

        Parameters:
            **embed_modality**: ``list``
                A list defining the specific modalities to align for data embedding.
        """
        prev_app_mod = self.embedder.val_emb.applying_mod
        assert len(embed_modality) <= len(prev_app_mod), \
            f"Invalid embedding modality: {embed_modality} vs {prev_app_mod}"
        self.embedder.val_emb.applying_mod = embed_modality
        return
    
    def _init_weights(self, module):
        """
        Initialize weights for the model.

        WARNING!
        Init embedding layer this way can break padding
        """
        if isinstance(module, (nn.Linear,)): # removed nn.Embedding
            module.weight.data.normal_(mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            if module.weight is not None:
                nn.init.ones_(module.weight)
        return

    @property
    def token_tensor(self) -> torch.Tensor:
        """
        Gene token tensor with int type
        """
        return torch.tensor(self.tokens.values, dtype=torch.int64)

    def configure_optimizers(self) -> dict:
        """
        Create the optimizer and the training learning rate schedule.

        Returns: ``dict``
            A dictionary containing the instantiated optimizer and learning rate scheduler configurations compatible with PyTorch Lightning.
        """
        return configure_optimizers(
            named_parameters = self.named_parameters(),
            **self.hparams
        )
  
    def training_step(self, batch, batch_idx:int = None) -> torch.Tensor:
        """
        Defines the training loop logic
        """
        full_loss, masked_loss = self.__get_loss(batch, cal_full_loss = False)
        
        # Init the log dict
        log_dict = {"train.masked_loss": masked_loss,}

        # Check full genome loss
        if full_loss is not None:
            log_dict["train.full_loss"] = full_loss

        # Check gradient norm
        if self.hparams.record_grad_norm:
            log_dict["train.grad_norm"] = self.cal_grad_norm()
            
        self.log_dict(log_dict, sync_dist=True, prog_bar=True)
        
        return masked_loss # (masked_loss + full_loss) / 2

    def validation_step(self, batch, batch_idx:int = None) -> None:
        """
        Defines the validation loop logic
        """
        full_loss, masked_loss = self.__get_loss(batch, cal_full_loss = True)

        self.log_dict(
            {
                "vali.full_loss": full_loss,
                "vali.masked_loss": masked_loss,
            }, 
            sync_dist=True,
            prog_bar=True
        )
        return

    def test_step(self, batch, batch_idx:int = None) -> None:
        """
        Defines the test loop logic
        """
        full_loss, masked_loss = self.__get_loss(batch, cal_full_loss = True)

        self.log_dict(
            {
                "vali.full_loss": full_loss,
                "vali.masked_loss": masked_loss,
            }, 
            sync_dist=True,
            prog_bar=True
        )
        return
    
    @torch.no_grad()
    def cal_grad_norm(self,) -> float:
        """
        Calculate the L2 gradient norm across all model parameters.

        Returns: ``float``
            The scalar value of the calculated gradient norm.
        """
        grad_norm = 0.0
        for p in self.parameters():
            if p.grad is None or p.requires_grad == False:
                continue
            grad_norm += torch.abs(p.grad.data.norm(2)).item()
        return grad_norm

    def to_dev(self, device) -> 'Masked_Pretrainer':
        """
        Move explicit model components directly to the specified computing device.

        Parameters:
            **device**: ``torch.device`` or ``str``
                The target device representation (e.g., 'cuda:0', 'cpu').

        Returns: ``Masked_Pretrainer``
            The instance of the model with parameters migrated to the device.
        """
        self.vbinnig = self.vbinnig.to(device) 
        self.input_dropout = self.input_dropout.to(device)
        self.embedder = self.embedder.to(device)
        self.encoder = self.encoder.to(device)
        if hasattr(self, 'rebuilder'):
            self.rebuilder = self.rebuilder.to(device)
        elif hasattr(self, 'mod1_rebuilder') and hasattr(self, 'mod2_rebuilder'):
            self.mod1_rebuilder = self.mod1_rebuilder.to(device)
            self.mod2_rebuilder = self.mod2_rebuilder.to(device)
        return self

    def partition(self, embed_mod:list = None, query_genes:pd.Index = None):
        """
        Partition the pretrainer model based on the specified modalities and genes.

        Parameters:
            **embed_mod**: ``list`` (default: None)
                The embedding modalities to be kept.
                Example of only using the second modality: ``[1]``.
                If ``None``, no partitioning will be done.
            **query_genes**: ``pd.Index`` (default: None)
                The genes invovled in the fine-tuning task.
                If ``None``, no partitioning will be done.
        
        Returns: ``pd.Index``
            The list of features (genes) to be kept.
        """
        # Partition the model if needed
        keep_genes = None
        if embed_mod is not None:
            self.__partition_modality(embed_mod)
            log.info(f"Keep modalities: {embed_mod}")
        if query_genes is not None:
            keep_genes = self.__partition_model(query_genes)
            log.info(f"Keep genes: {len(keep_genes)}; with {self.n_tf} TFs")
        return keep_genes



def load_or_init(ckpt_path: str = None,
                 token_dict_path: str = None,
                 config: dict = None,
                 config_key: str = "model_hparams",
                 ) -> Masked_Pretrainer:
    """
    Initialize the pretrainer model either from a checkpoint
    or with random weights based on the provided configuration.

    Parameters:
        **ckpt_path**: ``str``
            The path to the checkpoint file.
            If None, the model will be randomly initialized.
        **token_dict_path**: ``str``
            The path to the token dictionary file.
        **config**: ``dict``
            The config file loaded as a dictionary.
        **config_key**: ``str``
            The key in the config file for the model hyperparameters.
    
    Returns: ``Masked_Pretrainer``
        The initialized model.
    """
    # load
    if ckpt_path is not None:
        model = Masked_Pretrainer.load_from_checkpoint(
            ckpt_path,
            map_location = "cpu",
            token_dict = JSON.decode(token_dict_path),
        ).to_dev('cpu')
        log.info("Loaded pretrainer model")
    # random init
    else:
        assert config_key in config, \
            f"Config key '{config_key}' not found in config."
        model = Masked_Pretrainer(
            **config[config_key],
            token_dict = JSON.decode(token_dict_path),
        )
        log.info("Random initialized pretrainer model")
    return model