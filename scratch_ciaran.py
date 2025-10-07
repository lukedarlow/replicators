import torch
import torch.nn as nn
import numpy as np
import math
from tqdm.auto import tqdm
import umap
import matplotlib.pyplot as plt
import seaborn as sns


def plot(weights, scores):
    cmap = sns.color_palette('viridis', as_cmap=True)
    
    # Flatten weights for UMAP
    weights_flat = weights.reshape(weights.shape[0], -1)
    
    umapper = umap.UMAP(n_components=2,
                        n_neighbors=min(15, weights.shape[0]-1),
                        metric='cosine',
                        spread=1.0,
                        min_dist=0.1)
    x_locs = umapper.fit_transform(weights_flat)
    
    # Normalize scores for plotting
    normed_scores = (scores + 1) / 2
    normed_scores = (normed_scores - normed_scores.min()) / (normed_scores.max() - normed_scores.min() + 1e-8)
    
    fig = plt.figure(figsize=(20, 10))
    ax1 = fig.add_subplot(121)
    
    c = cmap(normed_scores)
    s = 5 * 60 * normed_scores
    ax1.scatter(x_locs[:, 0], x_locs[:, 1], s=s, c=c, edgecolors='none', alpha=0.7)
    ax1.set_xlim([x_locs[:, 0].min() - np.ptp(x_locs[:, 0]) * 0.1, 
                   x_locs[:, 0].max() + np.ptp(x_locs[:, 0]) * 0.1])
    ax1.set_ylim([x_locs[:, 1].min() - np.ptp(x_locs[:, 1]) * 0.1, 
                   x_locs[:, 1].max() + np.ptp(x_locs[:, 1]) * 0.1])
    ax1.set_title('Updated Individuals in Weight Space (UMAP)')
    
    ax2 = fig.add_subplot(122)
    # Each row is one individual's flattened weights
    weights_normed = (weights_flat - weights_flat.min()) / (weights_flat.max() - weights_flat.min() + 1e-8)
    ax2.imshow(weights_normed, cmap='viridis', aspect='auto')
    ax2.set_title('Weight Matrices (each row = one individual)')
    ax2.set_ylabel('Individual')
    ax2.set_xlabel('Flattened weight index')
    
    ax1.set_xticklabels([])
    ax1.set_yticklabels([])
    
    fig.tight_layout(pad=0.1)
    fig.savefig('test.png')
    plt.close(fig)

class Replicators(nn.Module):
    def __init__(self, d_hidden, pop_size, pairs_per_step):
        super().__init__()

        self.pop_size = pop_size
        self.d_hidden = d_hidden
        self.register_buffer('frequencies', torch.from_numpy(np.linspace(0, self.d_hidden//2, d_hidden//2)).float())

        self.register_parameter('individuals', nn.Parameter(torch.empty((pop_size, d_hidden, d_hidden)).uniform_(
                -1/math.sqrt(d_hidden + d_hidden),
                 1/math.sqrt(d_hidden + d_hidden)
        )))

        self.pairs_per_step = pairs_per_step
    

    def forward(self):

        select_indices = np.random.choice(np.arange(self.pop_size), size=self.pairs_per_step*2, replace=False)

        ind_A_indices = select_indices[:self.pairs_per_step]
        ind_B_indices = select_indices[self.pairs_per_step:]

        old_weights = self.individuals[ind_A_indices].clone()
        ind_A_params = self.individuals[ind_A_indices]
        ind_B_params = self.individuals[ind_B_indices]

        x = torch.arange(0, self.d_hidden**2, device=self.individuals.device).float().unsqueeze(1)
        frequencies = self.frequencies.unsqueeze(0)
                
        hf = torch.concatenate((torch.sin(2 * torch.pi * x * frequencies), torch.cos(2 * torch.pi * x * frequencies)), dim=-1) / self.d_hidden ** 2

        h1 = torch.einsum('ij,pjk->ipk', hf, ind_A_params)
        h2 = torch.einsum('ipj,pjk->ipk', h1, ind_B_params)

        new_weights = h2.mean(dim=-1).permute(1, 0)
        
        new_weights_rescaled = (new_weights - new_weights.mean(dim=1, keepdim=True))/(new_weights.std(dim=1, keepdim=True) + 1e-8)

        
        new_weights_rescaled = new_weights_rescaled.reshape(self.pairs_per_step, self.d_hidden, self.d_hidden)


        self.individuals.data[ind_A_indices] = new_weights_rescaled

        return new_weights_rescaled, old_weights


if __name__=='__main__':

    NUM_STEPS = 10000
    POP_SIZE = 1024
    D_HIDDEN = 32
    PAIRS_PER_STEP = 256
    TRACK_EVERY = 10

    replicators = Replicators(d_hidden=D_HIDDEN, pop_size=POP_SIZE, pairs_per_step=PAIRS_PER_STEP)
    replicators = replicators.to("mps")

    with torch.inference_mode():
        with tqdm(total=NUM_STEPS, initial=0, dynamic_ncols=True) as pbar:
            for stepi in range(NUM_STEPS):
                    new_weights, old_weights = replicators()
                    scores = torch.cosine_similarity(old_weights.flatten(1), new_weights.flatten(1))

                    if stepi % TRACK_EVERY == 0:
                        plot(new_weights.detach().cpu().numpy(), scores.detach().cpu().numpy())

                    pbar.set_description(f'Step {stepi} | Max score: {scores.max().item():.4f} | Mean score: {scores.mean().item():.4f} | Min score: {scores.min().item():.4f}')
                    pbar.update(1)