import matplotlib.pyplot as plt
from CGAN_Data import generate_latent_vector
import torch

def plot_generated_images(generator, latent_dim, n_classes, device, n_rows=5, n_cols=5):
    generator.eval()  # set to eval mode
    
    # Generate random noise and random labels
    z, labels = generate_latent_vector(latent_dim, n_rows * n_cols, n_classes, device)
    with torch.no_grad():
        fake_images = generator(z, labels).cpu()  # shape: (N, C, H, W)
    
    # Convert from (C,H,W) to (H,W) for grayscale
    fake_images = fake_images.permute(0, 2, 3, 1).numpy()
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols*2, n_rows*2))
    idx = 0
    for i in range(n_rows):
        for j in range(n_cols):
            ax = axes[i, j]
            ax.imshow(fake_images[idx].squeeze(), cmap='gray')
            ax.axis('off')
            ax.set_title(f"Class {labels[idx].item()}")
            idx += 1
    plt.tight_layout()
    plt.show()

# Example usage after each epoch:
# plot_generated_images(generator, latent_dim, n_classes, device, n_rows=5, n_cols=5)
