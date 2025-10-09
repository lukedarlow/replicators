import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_style("darkgrid")
import umap
import math
from tqdm.auto import tqdm

# Vendi score package
# pip install vendi_score
from vendi_score import vendi

class Replicators(nn.Module):
    """
    
    """
    def __init__(self, F, D, K):
        super().__init__()
        self.total_size = (F + 1) * D
        self.F = F
        self.register_buffer('frequencies', torch.from_numpy(np.linspace(1/(F/2), F/2, F//2)).float())
        self.D = D
        self.K = K

        in_dims = F
        out_dims = D

        self.register_parameter('w1', nn.Parameter(torch.empty((K, in_dims, out_dims)).uniform_(
                -1/math.sqrt(in_dims + out_dims),
                 1/math.sqrt(in_dims + out_dims)
        )))
        self.nw1 = in_dims * out_dims
        
        in_dims = D
        out_dims = 1
        self.register_parameter('w2', nn.Parameter(torch.empty((K, in_dims, out_dims)).uniform_(
                -1/math.sqrt(in_dims + out_dims),
                 1/math.sqrt(in_dims + out_dims)
        )))
        self.nw2 = in_dims * out_dims

    def get_weights(self):
        return torch.concatenate((self.w1.flatten(1), self.w2.flatten(1)), -1)
    
    def put_weights(self, new_weights):
        w1 = new_weights[:, :self.nw1].reshape(self.w1.shape)
        w2 = new_weights[:, self.nw1:].reshape(self.w2.shape)
        self.w1 = nn.Parameter(w1)
        self.w2 = nn.Parameter(w2)

    def mutate(self, mutation_rate=0.01, mutation_strength=0.1):
        old_weights = self.get_weights()
        mutation_mask = (torch.rand_like(old_weights) < mutation_rate).float()
        mutation_noise = torch.randn_like(old_weights) * mutation_strength
        new_weights = old_weights + mutation_mask * mutation_noise
        self.put_weights(new_weights)

    def crossover(self, scores, replicants, n_to_replace):
        ordering = torch.argsort(scores)
        select_probabilities = scores.detach().cpu().numpy()
        select_indices = np.random.choice(np.arange(len(scores)), size=n_to_replace*2, p=select_probabilities, replace=True)
        old_weights = self.get_weights()

        left_weights = old_weights[select_indices[:n_to_replace]]
        right_weights = old_weights[select_indices[n_to_replace:]]
        combo_mask = (torch.rand_like(left_weights) < 0.5).float()
        combo_weights = left_weights * combo_mask + right_weights * (1-combo_mask)
        # replicated_weights = replicants[select_indices]

        new_weights = torch.concatenate((combo_weights, old_weights[ordering[n_to_replace:]]), 0)
        self.put_weights(new_weights)



    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape = (B=self.total_size)
        """
        x = x.unsqueeze(1).expand(-1, self.K).unsqueeze(-1)/x.shape[0]
        x_fourier = torch.concatenate((torch.sin(2 * torch.pi * x * self.frequencies.reshape(1, 1, -1)), torch.cos(2 * torch.pi * x * self.frequencies.reshape(1, 1, -1))), -1)

                                      
        
        out = torch.einsum('tkf,kfd->tkd', x_fourier, self.w1)
        out = torch.relu(out)
        out = torch.einsum('tkd,kdg->tkg', out, self.w2).squeeze(-1)

        return out.T


def compute_vendi_score(weights):
    """
    Compute Vendi Score for model weights using the official vendi_score package.
    
    Args:
        weights: torch.Tensor of shape (K, weight_dim) containing model weights
    
    Returns:
        vendi_score: float, the Vendi Score measuring diversity
    """
    weights_np = weights.detach().cpu().numpy()
    
    # Compute RBF kernel matrix
    # Calculate pairwise squared distances
    pairwise_sq_dists = np.sum((weights_np[:, None, :] - weights_np[None, :, :]) ** 2, axis=2)
    
    # Use median heuristic for bandwidth selection
    bandwidth = np.median(pairwise_sq_dists[pairwise_sq_dists > 0])
    if bandwidth == 0:
        bandwidth = 1.0
    
    # Compute RBF kernel: K(x,y) = exp(-||x-y||^2 / (2 * bandwidth))
    K_matrix = np.exp(-pairwise_sq_dists / (2 * bandwidth))
    
    # Compute Vendi Score using the kernel matrix
    vs = vendi.score_K(K=K_matrix)
    
    return vs


def plot(weights, scores):
    umapper = umap.UMAP(n_components=2,
                        n_neighbors=15,
                        metric='cosine',
                        spread=1.0,
                        min_dist=0.1)
    x_locs = umapper.fit_transform(np.concatenate(weight_space, axis=0)).reshape(len(weight_space), K, 2)
    frame_i = len(weights) - 1
    weights_normed = (weights[frame_i] - np.min(weights[frame_i])) / (np.max(weights[frame_i]) - np.min(weights[frame_i]) + 1e-8)

    # print(f'Plotting frame {frame_i}')
    fig = plt.figure(figsize=(10 + 10, 10))
    ax1 = fig.add_subplot(121)
    normed_scores = (scores[frame_i]+1)/2
    normed_scores = (normed_scores - normed_scores.min()) / (normed_scores.max() - normed_scores.min() + 1e-8)
    c = cmap(normed_scores)
    s = 5 * 60 * normed_scores
    ax1.scatter(x_locs[frame_i,:,0], x_locs[frame_i, :, 1], s=s, c=c, edgecolors='none', alpha=0.7)
    ax1.set_xlim([np.min(x_locs[:, :, 0]) - np.ptp(x_locs[:, :, 0])*0.1, np.max(x_locs[:, :, 0]) + np.ptp(x_locs[:, :, 0])*0.1])
    ax1.set_ylim([np.min(x_locs[:, :, 1]) - np.ptp(x_locs[:, :, 1])*0.1, np.max(x_locs[:, :, 1]) + np.ptp(x_locs[:, :, 1])*0.1])

    ax2 = fig.add_subplot(122)
    ax2.imshow(cmap(weights_normed))
    ax1.set_xticklabels([])
    ax1.set_yticklabels([])
    ax2.set_xticklabels([])
    ax2.set_yticklabels([])
    ax2.axis('off')
    fig.tight_layout(pad=0.1)
    fig.savefig('test.png')


if __name__=='__main__':
    F = 32
    D = 16
    K = 512
    temperature = 0.1
    steps = 1000000
    n_to_replace = 10
    keep_each = 1000
    weight_space = []
    all_scores = []
    device = 'mps'
    replicators = Replicators(F, D, K).to(device)
    cmap = sns.color_palette('viridis', as_cmap=True)
    # combo_mask = (torch.rand_like(replicators.get_weights()[:1]) < 0.5).float()
    with torch.inference_mode():
        with tqdm(total=steps, initial=0, dynamic_ncols=True) as pbar:
            for stepi in range(steps):
                combo_mask = (torch.rand_like(replicators.get_weights()[:1]) < 0.5).float()
                
                old_weights = torch.clone(replicators.get_weights())
                normed_weights = old_weights#(old_weights - old_weights.mean(dim=0, keepdim=True))/(old_weights.std(dim=0, keepdim=True) + 1e-8)
                normed_weights = (normed_weights - normed_weights.mean(dim=1, keepdim=True))/(normed_weights.std(dim=1, keepdim=True) + 1e-8)
                replicators.put_weights(normed_weights)

                old_weights = torch.clone(replicators.get_weights())
                left_weights = old_weights[np.random.choice(np.arange(K), size=K, replace=False)]
                right_weights = old_weights
                combo_weights = left_weights * combo_mask + right_weights * (1-combo_mask)
                replicators.put_weights(combo_weights)

                
                x = torch.arange(0, replicators.total_size, device=device).float()
                new_replicators = replicators(x)
                

                # old_weights = replicators.get_weights()

                scores = torch.cosine_similarity(combo_weights, new_replicators)
                
                # Compute Vendi Score for diversity using the official package
                if stepi%keep_each == 0:
                    vendi_score = compute_vendi_score(combo_weights)
                
                pbar.set_description(f'Step {stepi} | Max score: {scores.max().item():.4f} | Mean score: {scores.mean().item():.4f} | Min score: {scores.min().item():.4f} | Vendi: {vendi_score:.2f}')

                # new_replicators = (new_replicators - new_replicators.mean(dim=0, keepdim=True))/(new_replicators.std(dim=0, keepdim=True) + 1e-8)
                # new_replicators = (new_replicators - new_replicators.mean(dim=1, keepdim=True))/(new_replicators.std(dim=1, keepdim=True) + 1e-8)
                replicators.put_weights(new_replicators)
                # replicators.crossover(torch.softmax(scores/temperature, 0), new_replicators, n_to_replace=n_to_replace)
                # replicators.mutate()
                

                if stepi%keep_each == 0:
                    weight_space.append(old_weights.detach().cpu().numpy())
                    all_scores.append(scores.detach().cpu().numpy())
                    weight_space = weight_space[-1:]
                    all_scores = all_scores[-1:]
                    plot(weight_space[-1:], all_scores[-1:])







