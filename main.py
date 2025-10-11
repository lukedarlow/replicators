import os
import torch
import torch.nn as nn
import numpy as np
import math
from tqdm.auto import tqdm

from viz import plot, create_umap_gif, plot_scores_over_time, plot_individual_heatmaps, plot_top_individuals_heatmaps

class Replicators(nn.Module):
    def __init__(self, d_hidden, pop_size, pairs_per_step, embedding_type='fourier', normalize=True, binary=False, non_linearity='tanh'):
        super().__init__()

        assert non_linearity in ("relu", "tanh", "none")

        self.pop_size = pop_size
        self.d_hidden = d_hidden
        self.pairs_per_step = pairs_per_step
        self.embedding_type = embedding_type
        self.normalize = normalize
        self.binary = binary

        if embedding_type == 'fourier':
            self.register_buffer('frequencies', torch.from_numpy(np.linspace(0, self.d_hidden//2, d_hidden//2)).float())
        elif embedding_type == 'random':
            self.register_buffer('random_embedding', nn.Parameter(torch.empty((self.d_hidden**2, self.d_hidden)).uniform_(-1/math.sqrt(self.d_hidden**2 + self.d_hidden), 1/math.sqrt(self.d_hidden**2 + self.d_hidden)), requires_grad=False))

        if non_linearity == 'relu':
            self.non_linearity = torch.nn.ReLU()
        elif non_linearity == 'tanh':
            self.non_linearity = torch.nn.Tanh()
        else:
            self.non_linearity = torch.nn.Identity()

        self.register_parameter('individuals', nn.Parameter(torch.empty((pop_size, d_hidden, d_hidden)).uniform_(-1/math.sqrt(d_hidden + d_hidden), 1/math.sqrt(d_hidden + d_hidden))))

    def get_hf(self):
        if self.embedding_type == 'fourier':
            x = torch.arange(0, self.d_hidden**2, device=self.individuals.device).float().unsqueeze(1)
            frequencies = self.frequencies.unsqueeze(0)
            hf = torch.concatenate((torch.sin(2 * torch.pi * x * frequencies), torch.cos(2 * torch.pi * x * frequencies)), dim=-1) / self.d_hidden ** 2
        elif self.embedding_type == 'random':
            hf = self.random_embedding
        else:
            raise NotImplementedError
        return hf

    def _interact(self, hf, source_params, target_params):
        h1 = torch.einsum('ij,pjk->ipk', hf, source_params)  # (d_hidden**2, pairs_per_step, d_hidden)
        h1 = self.non_linearity(h1)
        h2 = torch.einsum('ipj,pjk->ipk', h1, target_params)  # (d_hidden**2, pairs_per_step, d_hidden)
        new_weights = h2.mean(dim=-1).permute(1, 0)  # (pairs_per_step, d_hidden**2)
        if self.normalize:
            new_weights = new_weights / (new_weights.norm(dim=1, keepdim=True) + 1e-8)
        new_weights = new_weights.reshape(self.pairs_per_step, self.d_hidden, self.d_hidden)
        return new_weights

    def forward(self):

        if self.binary:
            self.individuals.data = (self.individuals.data > 0).float()

        old_individuals = self.individuals.data.clone() # (pop_size, d_hidden, d_hidden)

        select_indices = np.random.choice(np.arange(self.pop_size), size=self.pairs_per_step*2, replace=False) # (pairs_per_step*2,)

        ind_A_indices = select_indices[:self.pairs_per_step] # (pairs_per_step,)
        ind_B_indices = select_indices[self.pairs_per_step:] # (pairs_per_step,)

        ind_A_params = self.individuals[ind_A_indices] # (pairs_per_step, d_hidden, d_hidden)
        ind_B_params = self.individuals[ind_B_indices] # (pairs_per_step, d_hidden, d_hidden)

        hf = self.get_hf() # (d_hidden**2, d_hidden)
        
        new_weights_AB = self._interact(hf, ind_A_params, ind_B_params) # (pairs_per_step, d_hidden, d_hidden)
        new_weights_BA = self._interact(hf, ind_B_params, ind_A_params) # (pairs_per_step, d_hidden, d_hidden)

        new_individuals = self.individuals.data.clone() # (pop_size, d_hidden, d_hidden)
        new_individuals[ind_A_indices] = new_weights_AB # (pop_size, d_hidden, d_hidden)
        new_individuals[ind_B_indices] = new_weights_BA # (pop_size, d_hidden, d_hidden)
        self.individuals.data = new_individuals # (pop_size, d_hidden, d_hidden)

        return old_individuals, new_individuals, (ind_A_indices, ind_B_indices)

if __name__=='__main__':

    NUM_STEPS = 30
    POP_SIZE = 512
    D_HIDDEN = 4
    PAIRS_PER_STEP = POP_SIZE // 2
    TRACK_EVERY = 1

    replicators = Replicators(d_hidden=D_HIDDEN, pop_size=POP_SIZE, pairs_per_step=PAIRS_PER_STEP)
    replicators = replicators.to("mps")

    os.makedirs('logs', exist_ok=True)

    plot_individual_heatmaps(replicators.individuals.detach().cpu().numpy(), output_dir=f'logs/individual_heatmaps_{0}')

    # Tracking
    all_scores = []
    all_populations = []

    with torch.inference_mode():
        with tqdm(total=NUM_STEPS, initial=0, dynamic_ncols=True) as pbar:
            for stepi in range(NUM_STEPS):
                    old_weights, new_weights, (ind_A_indices, ind_B_indices) = replicators()

                    scores_A = torch.abs(torch.cosine_similarity(old_weights[ind_A_indices].flatten(1), new_weights[ind_A_indices].flatten(1)))
                    scores_B = torch.abs(torch.cosine_similarity(old_weights[ind_B_indices].flatten(1), new_weights[ind_B_indices].flatten(1)))
                    scores = torch.cat([scores_A, scores_B])
                    
                    if stepi % TRACK_EVERY == 0:
                        full_population = replicators.individuals.detach().cpu().numpy()
                        full_scores = np.zeros(POP_SIZE)
                        full_scores[ind_A_indices] = scores_A.detach().cpu().numpy()
                        full_scores[ind_B_indices] = scores_B.detach().cpu().numpy()
                        all_populations.append(full_population)
                        all_scores.append(scores.detach().cpu().numpy())
                        # plot(all_populations[-1], all_scores[-1])
                        plot_scores_over_time(all_scores, save_path='logs/scores_over_time.png')


                    # plot_individual_heatmaps(replicators.individuals.detach().cpu().numpy(), output_dir=f'logs/individual_heatmaps_{stepi+1}')

                    pbar.set_description(f'Step {stepi} | Max score: {scores.max().item():.4f} | Mean score: {scores.mean().item():.4f} | Min score: {scores.min().item():.4f}')
                    pbar.update(1)

        # plot_top_individuals_heatmaps(replicators.individuals.detach().cpu().numpy(), all_scores[-1], top_k=16)

        create_umap_gif(all_populations, all_scores, output_dir='logs/umap_frames', gif_path='logs/evolution.gif')
