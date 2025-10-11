import numpy as np
import umap
import matplotlib.pyplot as plt
import seaborn as sns
import imageio
from pathlib import Path
from tqdm.auto import tqdm
import os
sns.set_style("darkgrid")


def plot_individual_heatmaps(individuals, scores=None, output_dir='individual_heatmaps', step=None, max_size=10):
    """
    Plot and save a heatmap for each individual in the population.
    
    Parameters:
    -----------
    individuals : np.ndarray or torch.Tensor
        Population tensor of shape (pop_size, d_hidden, d_hidden)
    scores : np.ndarray or None
        Optional scores for each individual of shape (pop_size,)
    output_dir : str
        Directory to save the heatmap images
    step : int or None
        Optional step number to include in filenames
    """
    # Convert to numpy if needed
    if hasattr(individuals, 'detach'):
        individuals = individuals.detach().cpu().numpy()
    if scores is not None and hasattr(scores, 'detach'):
        scores = scores.detach().cpu().numpy()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    pop_size = individuals.shape[0]

    if max_size == "none":
        num_ind_to_plot = pop_size
    else:
        num_ind_to_plot = min(max_size, pop_size)
    
    # Determine colormap range across all individuals for consistency
    vmin = individuals.min()
    vmax = individuals.max()
    
    for i in range(num_ind_to_plot):
        fig, ax = plt.subplots(figsize=(8, 7))
        
        # Plot heatmap
        im = ax.imshow(individuals[i], cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Weight Value', rotation=270, labelpad=20)
        
        # Set labels
        ax.set_xlabel('Hidden Dimension')
        ax.set_ylabel('Hidden Dimension')
        
        # Create title
        title = f'Individual {i}'
        if step is not None:
            title += f' (Step {step})'
        if scores is not None:
            title += f'\nScore: {scores[i]:.4f}'
        ax.set_title(title)
        
        # Add grid
        ax.grid(False)
        
        # Save figure
        if step is not None:
            filename = f'individual_{i:04d}_step_{step:04d}.png'
        else:
            filename = f'individual_{i:04d}.png'
        
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close(fig)
    
    print(f"Saved {pop_size} heatmaps to {output_dir}/")


def plot_top_individuals_heatmaps(individuals, scores, top_k=10, output_dir='top_individuals', step=None):
    """
    Plot and save heatmaps for the top K individuals based on scores.
    
    Parameters:
    -----------
    individuals : np.ndarray or torch.Tensor
        Population tensor of shape (pop_size, d_hidden, d_hidden)
    scores : np.ndarray
        Scores for each individual of shape (pop_size,)
    top_k : int
        Number of top individuals to plot
    output_dir : str
        Directory to save the heatmap images
    step : int or None
        Optional step number to include in filenames
    """
    # Convert to numpy if needed
    if hasattr(individuals, 'detach'):
        individuals = individuals.detach().cpu().numpy()
    if hasattr(scores, 'detach'):
        scores = scores.detach().cpu().numpy()
    
    # Get top K indices
    top_indices = np.argsort(scores)[-top_k:][::-1]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Determine colormap range
    vmin = individuals[top_indices].min()
    vmax = individuals[top_indices].max()
    
    for rank, idx in enumerate(top_indices):
        fig, ax = plt.subplots(figsize=(8, 7))
        
        # Plot heatmap
        im = ax.imshow(individuals[idx], cmap='viridis', aspect='auto', vmin=vmin, vmax=vmax)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Weight Value', rotation=270, labelpad=20)
        
        # Set labels
        ax.set_xlabel('Hidden Dimension')
        ax.set_ylabel('Hidden Dimension')
        
        # Create title
        title = f'Rank {rank+1} - Individual {idx} (Score: {scores[idx]:.4f})'
        if step is not None:
            title = f'Step {step} | ' + title
        ax.set_title(title)
        
        # Add grid
        ax.grid(False)
        
        # Save figure
        if step is not None:
            filename = f'rank_{rank+1:02d}_individual_{idx:04d}_step_{step:04d}.png'
        else:
            filename = f'rank_{rank+1:02d}_individual_{idx:04d}.png'
        
        filepath = os.path.join(output_dir, filename)
        plt.savefig(filepath, dpi=100, bbox_inches='tight')
        plt.close(fig)
    
    print(f"Saved top {top_k} heatmaps to {output_dir}/")

def plot_scores_over_time(all_scores, save_path='scores_over_time.png'):
    """
    Plot the evolution of replication scores over time.
    
    Args:
        all_scores: List of score arrays, each containing scores for individuals at that timestep
        save_path: Path to save the plot
    """
    # Convert to numpy array for easier manipulation
    # Shape: (n_timesteps, n_individuals)
    scores_array = np.array(all_scores)
    n_timesteps, n_individuals = scores_array.shape
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot 1: Individual trajectories
    ax1 = axes[0]
    for i in range(n_individuals):
        ax1.plot(scores_array[:, i], alpha=0.5, linewidth=1, label=f'Individual {i}')
    
    ax1.set_xlabel('Timestep')
    ax1.set_ylabel('Replication Score')
    ax1.set_title('Individual Replication Scores Over Time')
    ax1.grid(True, alpha=0.3)
    if n_individuals <= 10:  # Only show legend if not too many individuals
        ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Plot 2: Statistics (mean, max, min)
    ax2 = axes[1]
    mean_scores = scores_array.mean(axis=1)
    max_scores = scores_array.max(axis=1)
    min_scores = scores_array.min(axis=1)
    std_scores = scores_array.std(axis=1)
    
    timesteps = np.arange(n_timesteps)
    
    ax2.plot(timesteps, mean_scores, label='Mean', linewidth=2, color='blue')
    ax2.plot(timesteps, max_scores, label='Max', linewidth=2, color='green', linestyle='--')
    ax2.plot(timesteps, min_scores, label='Min', linewidth=2, color='red', linestyle='--')
    ax2.fill_between(timesteps, mean_scores - std_scores, mean_scores + std_scores, 
                      alpha=0.3, color='blue', label='±1 Std Dev')
    
    ax2.set_xlabel('Timestep')
    ax2.set_ylabel('Replication Score')
    ax2.set_title('Score Statistics Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Scores over time plot saved to {save_path}")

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

def create_umap_gif(all_populations, all_scores, output_dir='umap_frames', gif_path='evolution.gif'):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Flatten all populations and stack them
    n_timesteps = len(all_populations)
    pop_size = all_populations[0].shape[0]
    
    # Reshape: (n_timesteps, pop_size, d, d) -> (n_timesteps * pop_size, d*d)
    all_data = np.concatenate([pop.reshape(pop_size, -1) for pop in all_populations], axis=0)
    
    print(f"Fitting UMAP on {all_data.shape[0]} points ({n_timesteps} timesteps × {pop_size} individuals)...")
    
    # Fit UMAP on all data at once
    umapper = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    embedding_all = umapper.fit_transform(all_data)

    # Split embedding back into timesteps
    embeddings = [embedding_all[i*pop_size:(i+1)*pop_size] for i in range(n_timesteps)]
    
    # Get global min/max for consistent axis limits
    all_x = embedding_all[:, 0]
    all_y = embedding_all[:, 1]
    x_min, x_max = all_x.min(), all_x.max()
    y_min, y_max = all_y.min(), all_y.max()
    
    # Add padding
    x_margin = (x_max - x_min) * 0.1
    y_margin = (y_max - y_min) * 0.1
    
    print("Creating frames...")
    frame_paths = []
    
    for i, (embedding, scores) in enumerate(tqdm(zip(embeddings, all_scores), total=len(embeddings))):
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Scatter plot with scores as color
        scatter = ax.scatter(
            embedding[:, 0], 
            embedding[:, 1], 
            c=scores, 
            cmap='viridis',
            s=20,
            alpha=0.6,
            vmin=0,
            vmax=1
        )
        
        ax.set_xlim(x_min - x_margin, x_max + x_margin)
        ax.set_ylim(y_min - y_margin, y_max + y_margin)
        
        # Remove all labels, ticks, spines, and grid
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.set_facecolor('white')
        fig.patch.set_facecolor('white')
        
        # Save frame
        frame_path = output_dir / f'frame_{i:04d}.png'
        plt.savefig(frame_path, dpi=100, bbox_inches='tight', facecolor='white')
        plt.close()
        
        frame_paths.append(frame_path)
    
    # Create GIF
    print(f"Creating GIF at {gif_path}...")
    images = [imageio.imread(path) for path in frame_paths]
    imageio.mimsave(gif_path, images, duration=0.5, loop=0)
    
    print(f"GIF saved to {gif_path}")