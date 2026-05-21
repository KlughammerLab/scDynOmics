#!/usr/bin/env python3
"""
Fine tuning modules

author: jy
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .peft import LoRA, Adapter



class AttentionPool1D(nn.Module):
    r"""
    Attention-based pooling over the feature dimension.

    \begin{equation}
    y_{i,j}
    \;=\;
    \sum_{k=1}^{d}
    \underbrace{
    \frac{
    \exp\!\bigl(w^{(2)\top}_{k}\,\tanh\bigl(W^{(1)}\,x_{i,j} + b^{(1)}\bigr)\bigr)
    }{
    \displaystyle\sum_{\ell=1}^{d}
    \exp\!\bigl(w^{(2)\top}_{\ell}\,\tanh\bigl(W^{(1)}\,x_{i,j} + b^{(1)}\bigr)\bigr)
    }
    }_{a_{i,j,k}}
    \;x_{i,j,k}
    \end{equation}


    Input:
        x : torch.Tensor of shape (batch_size, seq_len, embed_dim)
    Output:
        y : torch.Tensor of shape (batch_size, seq_len, 1)
    """

    def __init__(self, embed_dim: int, attn_hidden: int = 32):
        """
        Args:
            embed_dim: size of the last dimension (d in your model, e.g. 96)
            attn_hidden: size of the internal attention MLP
        """
        super().__init__()
        # Project each feature vector to an "attention hidden" space
        self.to_hidden = nn.Linear(embed_dim, attn_hidden, bias=True)
        # Score each hidden vector to produce unnormalized weights for each of the d channels
        self.to_scores = nn.Linear(attn_hidden, embed_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, d)
        returns:
        y: (B, N, 1), where
           y[i,j,0] = sum_k softmax_k(score_{i,j,k}) * x[i,j,k]
        """
        # 1) Map to the attention hidden space, apply a nonlinearity
        #    hidden: (B, N, attn_hidden)
        hidden = torch.tanh(self.to_hidden(x))

        # 2) Produce raw scores for each of the d features
        #    scores: (B, N, d)
        scores = self.to_scores(hidden)

        # 3) Normalize scores across the feature axis (dim=-1)
        #    weights: (B, N, d), sum over d = 1
        weights = F.softmax(scores, dim=-1)

        # 4) Weighted sum over the feature axis, keepdim → output shape (B, N, 1)
        #    weights * x: (B, N, d) → sum → (B, N)
        pooled = (weights * x).sum(dim=-1, keepdim=True)
        return pooled
    


class FT_Encoder(nn.Module):
    """
    Fine-Tuning Encoder that adapts a pretrained model for downstream tasks.

    This wrapper module adapts the pretrained Masked_Pretrainer encoder for 
    downstream fine-tuning and classification tasks. It manages the injection of 
    Parameter-Efficient Fine-Tuning (PEFT) mechanisms like LoRA and Adapters.
    """
    def __init__(self,
                 base_model = None,
                 unfreeze_embedder:bool = False,
                 unfreeze_embedder_target:str = "sgt",
                 lora_type:str = None,
                 shortcut_type:str = None,
                 pre_block_num:int = None,
                 lora_latent_dim:int = 4,
                 lora_dropout:float = 0.0,
                 lora_bias:bool = False,
                 lora_activation:str='relu',
                 pool_method:str = None,
                 pool_attn_hidden:int = 32,
                 pool_out_size:int = 1,
                 **kwargs
                 ):
        """
        Parameters: 
            **base_model**: ``Masked_Pretrainer`` (default: ``None``)
                The pretrained foundation model to build upon.

            **unfreeze_embedder**: ``bool`` (default: ``False``)
                Whether to unfreeze the initial embedding layers.
            
            **unfreeze_embedder_target**: ``str`` (default: ``"sgt"``)
                Which sub-embedding to unfreeze: ``"sgt"`` (gene-token / position embedding),
                ``"val"`` (value-bin embedding),
                or ``"all"``.

            **lora_type**: ``str`` (default: ``None``)
                The PEFT architecture to apply ("lora", "adapter").

            **shortcut_type**: ``str`` (default: ``None``)
                Type of shortcut connection for adapters.

            **pre_block_num**: ``int`` (default: ``None``)
                Number of pre-blocks to freeze or adapt.

            **lora_latent_dim**: ``int`` (default: ``4``)
                The intermediate rank size for the LoRA projection matrices.

            **lora_dropout**: ``float`` (default: ``0.0``)
                Dropout probability applied to the LoRA module.

            **lora_bias**: ``bool`` (default: ``False``)
                If True, trains the bias terms in the LoRA modules.

            **lora_activation**: ``str`` (default: ``'relu'``)
                Activation function for LoRA.

            **pool_method**: ``str`` (default: ``None``)
                Sequence pooling technique ("avg", "max", "attn").

            **pool_attn_hidden**: ``int`` (default: ``32``)
                Hidden dimension size used if pool_method is "attn".

            **pool_out_size**: ``int`` (default: ``1``)
                Target output size for the pooling layer.

            **kwargs**: ``dict``
                Additional keyword arguments.
        """
        # Save the hyperparameters
        super().__init__()
        self.tokens = base_model.token_tensor
        self.output_dim = base_model.hparams.seq_len

        # Init the preprocessing layers
        self.vbinnig = base_model.vbinnig
        self.init_embedder = base_model.embedder

        # Set the LoRA type
        if lora_type is None:
            lora = None
        elif lora_type == "lora":
            lora = LoRA
        elif lora_type == "adapter":
            lora = Adapter
        else:
            raise ValueError("Invalid LoRA type")

        # Check using LoRA or not
        if lora is None:
            self.encoder = base_model.encoder
        else:
            self.encoder = lora(
                base_model = base_model.encoder,
                shortcut_type = shortcut_type,
                pre_block_num = pre_block_num,
                num_layers = base_model.hparams.num_layers,
                embed_dim = base_model.hparams.embed_dim,
                latent_dim = lora_latent_dim,
                lora_dropout = lora_dropout,
                lora_bias = lora_bias,
                lora_activation = lora_activation,
            )

        # Mirror encoder freeze on the gene-token embedding by default
        if getattr(self.encoder, "lora_mode", None) == "frozen":
            self.unfreeze_embedder(
                mode=unfreeze_embedder,
                target=unfreeze_embedder_target
            )

        # Init the pooling layer
        if pool_method is None:
            self.output_dim *= base_model.hparams.embed_dim
            self.pool_flat = nn.Flatten()
        else:
            self.output_dim *= pool_out_size
            if pool_method == "avg":
                pool_layer = nn.AdaptiveAvgPool1d(
                    output_size = pool_out_size
                )
            elif pool_method == "max":
                pool_layer = nn.AdaptiveMaxPool1d(
                    output_size = pool_out_size,
                    return_indices = False
                )
            elif pool_method == "attn":
                assert pool_out_size == 1, \
                    "Attention pooling only supports output size of 1"
                pool_layer = AttentionPool1D(
                    embed_dim = base_model.hparams.embed_dim,
                    attn_hidden = pool_attn_hidden
                )
            else:
                raise ValueError(f"Invalid Pooling Method: {pool_method}")
            self.pool_flat = nn.Sequential(pool_layer, nn.Flatten())

    def unfreeze_embedder(self, mode: bool = False, target: str = "all"):
        """
        Toggle ``requires_grad`` on the init_embedder sub-modules.

        Parameters:
            **mode**: ``bool`` (default: ``False``)
                ``False`` freezes (requires_grad=False), ``True`` unfreezes.
                Naming mirrors ``Freezer.unfreeze_base_model``.

            **target**: ``str`` (default: ``"all"``)
                Which sub-embedding to toggle: ``"sgt"`` (gene-token /
                position embedding), ``"val"`` (value-bin embedding), or
                ``"all"``. Unknown targets raise ``ValueError``.
        """
        if target not in ("sgt", "val", "all"):
            raise ValueError(
                f"target must be 'sgt', 'val', or 'all', got {target!r}"
            )
        if target in ("sgt", "all") and hasattr(self.init_embedder, "sgt_emb"):
            for p in self.init_embedder.sgt_emb.parameters():
                p.requires_grad = mode
        if target in ("val", "all") and hasattr(self.init_embedder, "val_emb"):
            for p in self.init_embedder.val_emb.parameters():
                p.requires_grad = mode

    def get_init_embedding(self, x) -> torch.Tensor:
        """
        Get the initial embedding for the input tensor x by applying the vbinnig and init_embedder layers.

        Parameters: 
            **x**: ``torch.Tensor``
                The input tensor to be embedded.
        
        Returns: ``torch.Tensor``
            The initial embedding of the input tensor.
        """
        return self.init_embedder(self.vbinnig(x), self.tokens)

    def forward(self, x, explaining:bool = False, **kwargs) -> torch.Tensor:
        # Skip the embedding layer since the input should be embedded
        out = self.get_init_embedding(x) if not explaining else x

        # Get the final embedding
        out = self.encoder(out)

        # Get the final output
        out = self.pool_flat(out)
        return out
