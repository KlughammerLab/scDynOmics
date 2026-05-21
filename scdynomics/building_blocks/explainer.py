#!/usr/bin/env python3
"""
Model explanation modules

author: jy
"""
import time
import logging
import pandas as pd
from captum.attr import IntegratedGradients
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset


log = logging.getLogger(__name__)



def decomp_batch(batch):
    """
    Decompose batch data to x and y
    """
    # batch can be (x, y) or just x; handle common container types
    if isinstance(batch, (list, tuple)):
        assert len(batch) <= 2
        if len(batch) == 2:
            x, y = batch
        else:
            x = batch[0]
            y = None
    else:
        x = batch
        y = None
    return x, y



class Basic_Clf_Explainer():
    """
    Basic Classifier Explainer
    """
    def __init__(self,
                 model,
                 dataset = None,
                 exp_batch_size:int = 1,
                 multiply_by_inputs:bool = True,
                 n_dataloader_workers:int = 10,
                 device:str = "cuda",
                 precision:str = "medium",
                 verbose:bool = False,
                 explain_method:str = 'gausslegendre',
                 explain_step:int = 50,
                 **kwargs
                 ):
        torch.set_float32_matmul_precision(precision)
        self.dataset = dataset
        self.exp_batch_size = exp_batch_size
        self.n_dataloader_workers = n_dataloader_workers
        self.explain_method = explain_method
        self.explain_step = explain_step
        self.verbose = verbose

        # # Get the background data
        # sss = StratifiedShuffleSplit(
        #     n_splits=1,
        #     test_size=background_fraction,
        #     random_state=seed
        # )
        # total_label = [
        #     dataset.reverse_label_dict[
        #         dataset.adata.obs[dataset.label_key].iloc[idx]
        #     ]
        #     for idx in range(len(dataset.adata.obs.index))
        # ]
        # majority, bg_index = next(sss.split(
        #     dataset.adata.obs.index,
        #     total_label
        # ))

        # Set the device
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Set the model and explainer
        self.model = model.to(self.device)
        # self.explainer = GradientExplainer(
        #     self.model,
        #     self.__get_init_embedding(
        #         torch.stack([
        #             torch.Tensor(dataset.__getitem__(i)[0])
        #             for i in bg_index
        #         ]).to(self.device)
        #     ),
        #     batch_size = exp_batch_size,
        #     # device = self.device,
        #     local_smoothing = local_smoothing,
        #     # partial_cpu = partial_cpu,
        # )
        self.explainer = IntegratedGradients(
            self.model,
            multiply_by_inputs = multiply_by_inputs,
        )

    def __call__(self,
                 class_index:int = None,
                 dataloader:DataLoader = None,
                 ):
        """
        Process for standard mode and contrast mode
        """
        # Explaining
        answer = None
        for idx, batch in enumerate(dataloader):
            start_time = time.time()
            if self.verbose:
                log.info(f'\tProcessing {idx+1}th batch...')

            data, _ = decomp_batch(batch)
            scores = self.explainer.attribute(
                self.__get_init_embedding(data.to(self.device)),
                baselines = self.__get_init_embedding(
                    torch.zeros_like(data).to(self.device)
                ),
                target=class_index,
                additional_forward_args=None,
                n_steps=self.explain_step,
                method=self.explain_method,
                internal_batch_size=self.exp_batch_size,
                return_convergence_delta=False,
            ).cpu()

            # Update the answer
            if answer is None:
                answer = scores
            else:
                answer = torch.cat((answer, scores), dim=0)

            if self.verbose:
                finish_time = (time.time() - start_time) / 60
                log.info(f'\t\tFinished batch {idx+1}: {finish_time:.2f} minutes')
            torch.cuda.empty_cache()

        # Check answer dimension
        if answer is None:
            return None, None
        elif len(answer.shape) > 2:
            answer = torch.sum(answer, dim=-1)
            assert len(answer.shape) == 2
            # Calculate means and stds
            return torch.mean(answer, dim=0), torch.std(answer, dim=0)
        else:
            return torch.mean(answer, dim=0)[0], torch.std(answer, dim=0)[0]

    @torch.no_grad()
    def stratify_dataset(self, 
                         class_index:int = None,
                         sample_limit:int = None,
                         sample_method:str = 'top',
                         ):
        """
        Calculate the loss values for every sample in the dataset
        """
        # Load the model to device
        t_model = self.model.to(self.device)
        t_model.eval()

        # Make dataloader with each sample as a batch
        dataloader = DataLoader(
            self.dataset.stratify(class_index),
            num_workers = self.n_dataloader_workers,
            batch_size = 1,
            shuffle = False
        )

        # Calculate the loss for every sample
        record = {
            'loss': [],
            'gap': [],
            'decision': [],
            # 'entropy': [],
        }

        for i, batch in enumerate(dataloader):
            x, y = decomp_batch(batch)
            x = x.to(t_model.device)

            # Forward pass
            out = t_model(x).detach().cpu()

            # Measure the gap between the predicted class and the query class
            prob_out = nn.functional.softmax(out, dim=-1)[0]
            gap = prob_out[class_index] - torch.max(
                torch.cat(
                    [prob_out[:class_index], prob_out[class_index+1:]],
                    dim=-1
                ),
                dim=-1
            ).values.item()
            record['gap'].append(gap)
            record['decision'].append(torch.argmax(prob_out, dim=-1).item())
            
            # # Measure the entropy of the output distribution
            # C = prob_out.size(-1)
            # logp = torch.log(torch.clamp(prob_out, min=eps))
            # entropy = (-(prob_out * logp).sum(dim=-1)).detach().cpu().numpy()
            # entropy_norm = entropy / (np.log(float(C)) + eps)
            # record['entropy'].append(entropy_norm.item())

            # Measure the correctness loss
            if y is not None:
                record['loss'].append(t_model.criterion(out, y).item())
            
        # Clean up
        torch.cuda.empty_cache()
        if len(record['loss']) == 0: del record['loss']
        rec = pd.DataFrame(record)
        # rec['conf_score'] = (1 + rec['gap']) * rec['entropy']

        # Keep those the model can predict correctly
        keep_samples = rec[rec['decision'] == class_index].index.tolist()
        log.info(f"Explainer: {len(keep_samples)} samples predicted as class {class_index}.")
        explain_data = Subset(self.dataset, keep_samples)
        rec = rec[rec['decision'] == class_index].reset_index(drop=True)

        if sample_limit is not None and len(keep_samples) > 0:
            sample_limit = min(sample_limit, len(explain_data))

            # Sort the samples 
            if 'loss' in rec.columns:
                sorted_rec = rec.sort_values('loss', ascending=True)
            else:
                sorted_rec = rec.sort_values('gap', ascending=False)
            
            # Sample the indices across the enitre distribution
            if sample_method.lower() == 'distribution':
                indices = (
                    sorted_rec.iloc[
                        [
                            int(i * (len(rec) - 1) / max(sample_limit-1, 1))
                            for i in range(sample_limit)
                        ]
                    ].index.tolist()
                )
            # Focus on top ones
            elif sample_method.lower() == 'top':
                indices = sorted_rec.iloc[:sample_limit].index.tolist()
            # Error for unimplemented methods
            else:
                raise NotImplementedError(
                    f"Sample method {sample_method} not implemented."
                )
            
            explain_data = Subset(explain_data, indices)

        return DataLoader(
            explain_data,
            num_workers = self.n_dataloader_workers,
            batch_size = 1,
            shuffle = False
        )

    def __get_init_embedding(self, data):
        """
        Get the embedding of the data
        """
        if hasattr(self.model, 'get_init_embedding'):
            return self.model.get_init_embedding(data)
        else:
            return data