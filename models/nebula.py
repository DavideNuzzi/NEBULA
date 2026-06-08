import math
import torch
import torch.nn as nn

from tqdm import tqdm
from os import PathLike
from torch.optim import Adam, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from typing import Dict, Any, Optional, List, Union, Mapping
from models.layers import BaseEncoder, BaseDecoder, Transition

LOG2PI = math.log(2.0 * math.pi) 

# NEural and Behavioral modeling through Unified LAtent dynamics
class NEBULA(nn.Module):

    def __init__(
        self,
        encoder: BaseEncoder,
        transition: Transition,
        target_decoders: Mapping[str, BaseDecoder],
        transition_weight: float = 1,
        prior_weight: float = 0.01,
        repulsion_weight: float = 1,
        multistep_consistency_weight: float = 0,
        prior_decoding_weight: float = 0,
        inverse_temperature: float = 1,
    ):
        super().__init__()
        self.encoder = encoder
        self.transition = transition
        self.target_decoders = nn.ModuleDict(target_decoders)

        self.transition_weight = transition_weight
        self.prior_weight = prior_weight

        self.repulsion_weight = repulsion_weight
        self.multistep_consistency_weight = multistep_consistency_weight
        self.prior_decoding_weight = prior_decoding_weight
        self.inverse_temperature = inverse_temperature

    # Forward should just produce all the means, logvars, z samples, target predictions
    def forward(self, x: torch.Tensor, K_samples: int = 1) -> Dict[str, Any]:
        
        if x.ndim == 2:   # (T, F) -> (1, T, F)
            x = x.unsqueeze(0)
       
        # Repeat input for K samples
        x_tiled = x.unsqueeze(0).expand(K_samples, *x.shape).contiguous()
        
        # Encode the whole input data sequence
        z_enc, mu_enc, logvar_enc = self.encoder(x_tiled)

        # Transition step
        z_trans, mu_trans, logvar_trans = self.transition(z_enc)

        # Decode all target labels from the posterior samples
        target_preds: Dict[str, torch.Tensor] = {}
        for name, decoder in self.target_decoders.items():
            target_preds[name] = decoder(z_enc) 

        return {'z_enc': z_enc, 'mu_enc': mu_enc, 'logvar_enc': logvar_enc,
                'z_trans': z_trans, 'mu_trans': mu_trans, 'logvar_trans': logvar_trans,
                'target_preds': target_preds}
       

    def compute_log_probs(self, forward_outs: Dict[str, Any], y_targets: Dict[str, Any]) -> Dict[str, Any]:
        
        # Compute log(w) = log(p(y,z)/q(z|x)) splitting it into the
        # fundamental log-probability terms for the IWAE objective.
        
        # Get the relevant terms
        z_enc, mu_enc, logvar_enc = forward_outs['z_enc'], forward_outs['mu_enc'], forward_outs['logvar_enc']
        mu_trans, logvar_trans = forward_outs['mu_trans'], forward_outs['logvar_trans']
        target_preds = forward_outs['target_preds']
   
        # Posterior Term: log q(z|x)
        log_q_z = self.encoder.log_prob(z_enc, mu_enc, logvar_enc)

        # Prior term: log p(z_0)
        z0_enc = z_enc[..., 0, :]
        log_p_z0 = -0.5 * (z0_enc.pow(2).sum(dim=-1) + z0_enc.size(-1) * math.log(2 * math.pi))
        
        # Prior transition term: log p(z_{t+1} | z_t)
        log_p_z_trans = self.transition.log_prob(
            z_enc[..., 1:, :], 
            mu_trans[..., :-1, :], 
            logvar_trans[..., :-1, :]
        )
        
        # Likelihood term: log p(y|z)
        log_p_y_given_z_dict = {}
        for name, pred in target_preds.items():

            target_true = y_targets[name]
            log_p_y_per_step = self.target_decoders[name].log_prob(pred, target_true) # type: ignore
            log_p_y_given_z_dict[name] = log_p_y_per_step.mean(dim=-1)
        
        return {
            'log_q_z': log_q_z,
            'log_p_z0': log_p_z0,
            'log_p_z_trans': log_p_z_trans,
            'log_p_y_given_z_dict': log_p_y_given_z_dict
        }


    def step(self, batch: Dict[str, Any], K_samples: int = 1) -> Dict[str, Any]:
        
        # Get model outputs and log-probabilities
        x = batch['neural']
        y_targets = batch['targets']
        
        forward_outs = self.forward(x, K_samples)
        log_probs = self.compute_log_probs(forward_outs, y_targets)

        # Compute the component-wise and total log-weights
        # To enable detailed diagnostics, we reconstruct the log-weights from their components.
        # It is assumed that compute_log_probs provides the necessary fine-grained terms.
        log_q_z = log_probs['log_q_z']
        log_p_z0 = log_probs['log_p_z0']
        log_p_z_trans = log_probs['log_p_z_trans']
        log_p_y_given_z_dict = log_probs['log_p_y_given_z_dict']

        # Compute the log-weights
        log_w_prior = log_p_z0 - log_q_z[..., 0]
        log_w_trans = log_p_z_trans.mean(dim=-1) - log_q_z[..., 1:].mean(dim=-1)
        log_w_dec = log_p_y_given_z_dict

        # Compute S = log(w)
        S = self.prior_weight * log_w_prior + self.transition_weight * log_w_trans + sum(log_w_dec.values())

        # Precision
        S = S * self.inverse_temperature

        # Compute the IWAE loss
        # Subtract max trick for numerical stability
        S_max = S.max(dim=0, keepdim=True).values      # (1,B)
        S_centered = S - S_max                        # (K,B)
        
        # Compute IW-ELBO and loss
        logsum = torch.logsumexp(S_centered, dim=0)   # (B,)
        iw_elbo = (logsum + S_max.squeeze(0) - math.log(S.size(0))).mean() / self.inverse_temperature
        loss = -iw_elbo

        # Repulsive loss trick
        z_enc = forward_outs['z_enc']

        K, B, T, D = z_enc.shape
        z_batch = z_enc.reshape(K * B, T, D)
        z_norms_sq = torch.sum(z_batch**2, dim=2, keepdim=True)
        dot_product = z_batch @ z_batch.transpose(1, 2)
        z_dist_sq = z_norms_sq - 2 * dot_product + z_norms_sq.transpose(1, 2)
        z_dist_sq.clamp_(min=0)
        z_dist_sq.diagonal(dim1=-2, dim2=-1).fill_(float('inf'))
        loss_repulsive = torch.exp(-z_dist_sq).mean()

        # Compute the total loss for backpropagation
        total_loss = loss + self.repulsion_weight * loss_repulsive

        # Diagnostics and visualizations
        with torch.no_grad():
            # Compute weights
            w_tilde = torch.exp(S_centered - logsum.unsqueeze(0)) # (K,B)

            # Compute the contribution of each term to the IW-ELBO
            iw_init = (w_tilde * log_w_prior).sum(dim=0).mean()
            iw_tr   = (w_tilde * log_w_trans).sum(dim=0).mean()
            iw_dec  = {name: (w_tilde * v).sum(dim=0).mean() for name, v in log_w_dec.items()}

            # Entropy correction term
            logZ = torch.logsumexp(S_centered, dim=0, keepdim=True)   # (1,B)
            H = -(w_tilde * (S_centered - logZ)).sum(dim=0)           # (B,)
            entropy_term = (H - math.log(w_tilde.size(0))).mean()

        losses = {
            'total_loss': total_loss,
            'entropy': -entropy_term.detach(),
            'loss_prior': -iw_init.detach(),
            'loss_transition': -iw_tr.detach(),
            'loss_targets': {n: -v.detach() for n, v in iw_dec.items()},
            'iw_elbo': -iw_elbo.detach(),
            'loss_repulsive': loss_repulsive
        }

        return losses


    def fit(self,
            dataset,
            iterations: int,
            batch_size: int = 128,
            window_len: int = 2,
            K_samples: int = 1,
            optimizer: Optional[Optimizer] = None,
            show_progress: bool = True,
            save_training_manifold_skip = None,
            ) -> Dict[str, List[float]]:

        # Set the model in training mode
        self.train()

        # Instantiate an optimizer if not provided 
        if optimizer is None:
            optimizer = Adam(self.parameters(), lr=3e-4)

        scheduler = CosineAnnealingLR(optimizer, T_max=iterations)

        # Compute total window length
        max_start = dataset.T - window_len

        # Loss history
        history = dict()

        # Initialize the progress bar and start training
        pbar = tqdm(range(iterations), disable=not show_progress)

        # Training animation
        if save_training_manifold_skip is not None:
            encoder_manifold_history = []

        for it in pbar:

            # Sample a random batch
            idxs = torch.randint(low=0, high=max_start, size=(batch_size,), 
                                 device=dataset.device, dtype=torch.long)
            
            batch = dataset.gather(idxs, window_len)
            
            # Optimization step
            optimizer.zero_grad()

            losses = self.step(batch, K_samples)
            losses['total_loss'].backward()

            optimizer.step()
            scheduler.step()

            # Statistics tracking
            
            # At first iteration initialize a list for each stat and handle the nested lists
            # Then add the corresponding stat value for the current iteration
            for stat_name, stat_value in losses.items():
                if isinstance(stat_value, torch.Tensor):
                    if stat_name not in history:
                        history[stat_name] = []
                    history[stat_name].append(stat_value.item())
                elif isinstance(stat_value, dict):
                    for key in stat_value:
                        key_name = stat_name + '_' + key
                        if key_name not in history:
                            history[key_name] = []
                        history[key_name].append(stat_value[key].item())

            # Progress bar text
            if show_progress:
                progress_str = " | ".join([f"{key}: {value[-1]:.4f}" for key, value in history.items()])
                pbar.set_description(progress_str)
                # pbar.set_postfix({k: v[-1] for k, v in history.items()})

            # Test for spikes
            # if it > 1000:
            #     if (history['total_loss'][-1] - history['total_loss'][-2]) / history['total_loss'][-2] > 0.5:
            #         print(f'Spike a indice {idxs}')

            #
            if save_training_manifold_skip is not None:
                if (it + 1) % save_training_manifold_skip == 0:
                    z_latent, mu_latent, _ = self.encoder(dataset.neural.data)
                    encoder_manifold_history.append(mu_latent.detach().cpu().numpy())

        if save_training_manifold_skip is not None:
            history['z_training_history'] = encoder_manifold_history

        return history
    
    
    def generate(self,
                 *,                       # keyword-only API
                 num_steps: int,
                 x0: Optional[torch.Tensor] = None,
                 z0: Optional[torch.Tensor] = None,
                 ) -> Dict[str, Any]:

        self.eval()

        with torch.no_grad():
            # If the starting point is the neural data, encode it first
            if z0 is None:
                if x0 is None:
                    raise ValueError("generate: provide either x0 or z0")
                x0 = x0.view(1,1,1,-1)

                z_current, _, _ = self.encoder(x0)
            else:
                z_current = z0

            # Adjust the shape 
            if z_current.ndim == 2:
                z_current = z_current[-1,:]
            elif z_current.ndim == 3: 
                z_current = z_current[-1,-1,:]

            # Rollout
            zs = [z_current]
            
            mu_seq = []
            logvar_seq = []

            for _ in range(num_steps):
                z_next, mu_next, logvar_next = self.transition(z_current)

                # logvar_next -= 3
                # print(torch.exp(logvar_next)**0.5)
                # z_next = self.transition.gaussian_module.sample(mu_next, logvar_next)
               # z_next, mu_next, logvar_next = self.transition(z_current)

                # z_next = mu_next
                zs.append(z_next)
                mu_seq.append(mu_next)
                logvar_seq.append(logvar_next)
                
                z_current = z_next
            
            z_sequence = torch.cat(zs, dim=-2).squeeze()                         # (num_steps+1, Z)
            logvar_seq = torch.cat(logvar_seq, dim=-2).squeeze()                         # (num_steps+1, Z)
            mu_seq = torch.cat(mu_seq, dim=-2).squeeze()
            
            # Decode targets
            target_preds = {
                n: dec(z_sequence.unsqueeze(0)).squeeze(0)            # (num_steps+1, …)
                for n, dec in self.target_decoders.items()
            }

        return {'z_sequence': z_sequence,
                'logvar_sequence': logvar_seq,
                'mu_sequence': mu_seq,
                'target_preds': target_preds}


    def summary(self, input_features: int):

        device = next(self.parameters()).device

        dummy_x = torch.zeros((1,1,input_features), dtype=torch.float32, device=device)
        dummy_z, _, _ = self.encoder(dummy_x)
        _ = self.transition(dummy_z)

        encoder_param_count = sum(p.numel() for p in self.encoder.parameters()) 
        transition_param_count = sum(p.numel() for p in self.transition.parameters()) 

        print(f'{"Module":<{15}}{"Parameters":<{15}}')
        print(f'{"-"*30:<{30}}')
        print(f'{"Encoder":<{15}}{encoder_param_count:<{15}}')
        print(f'{"Transition":<{15}}{transition_param_count:<{15}}')

        dec_params_count = {}

        for name in self.target_decoders:
            dummy_y_preds = self.target_decoders[name](dummy_z)
            decoder_param_count = sum(p.numel() for p in  self.target_decoders[name].parameters()) 
            dec_params_count[name] = decoder_param_count
           
        if len(dec_params_count) > 1:
            print(f'{"Decoders":<{15}}{sum(dec_params_count.values()):<{15}}')
        else:
            print(f'{"Decoders":<{15}}')

        for name in dec_params_count:
            print(f'{"-" + name:<{15}}{dec_params_count[name]:<{15}}')

        total_params = encoder_param_count + transition_param_count + sum(dec_params_count.values())

        print(f'{"-"*30:<{30}}')
        print(f'{"Total":<{15}}{total_params:<{15}}')


    def save(self, path: Union[str, PathLike]):
        torch.save(self.state_dict(), path)

    def load(self, path: Union[str, PathLike], map_location: str = "cpu"):
        state_dict = torch.load(path, map_location=map_location)
        self.load_state_dict(state_dict)
        return self
    
