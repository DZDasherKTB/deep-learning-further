import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from typing import Sequence, Optional
from pathlib import Path
import math
import os
import cv2

# --- ImageLoader Class ---
class FlowerDataset(Dataset):
    """
    A custom PyTorch Dataset for loading images from a directory.
    Assumes the images are sorted into subdirectories, with each
    subdirectory representing a category (e.g., "daisy", "dandelion").
    """
    def __init__(self, root_dir, img_size=64, transform=None):
        self.root_dir = root_dir
        self.img_size = img_size
        self.transform = transform

        # Collect all image paths from the subdirectories
        self.samples = []
        if not os.path.exists(root_dir):
            print(f"Warning: Root directory not found: {root_dir}")
            return
            
        folders = sorted(os.listdir(root_dir))
        for folder in folders:
            folder_path = os.path.join(root_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            for img_name in os.listdir(folder_path):
                img_path = os.path.join(folder_path, img_name)
                self.samples.append(img_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]

        # Use OpenCV for image loading and resizing
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        # Apply transformations if provided
        if self.transform:
            img = self.transform(img)
        else:
            # Default transformation to tensor and normalize
            img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        return img

# --- Hyperparameters and Device Setup ---
NO_EPOCHS = 10
BATCH_SIZE = 64
T = 500  # Number of diffusion timesteps
IMAGE_SIZE = 64
PRINT_FREQUENCY = 10
device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {device}")

# --- Helper Functions and Noise Schedule ---
def noise_schedule(T, schedule_type='linear'):
    """
    Creates a linear noise schedule for a given number of timesteps T.
    The schedule dictates how much noise is added at each step.
    """
    if schedule_type == 'linear':
        betas = torch.linspace(1e-4, 0.02, T, device=device)
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")

    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)

    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)

    return betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod

def forward_diffusion_sample(x0, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod):
    """
    Forward diffusion process. Takes a clean image x0 and a timestep t,
    and returns a noisy image xt and the noise that was added.
    Equation: $x_t = \\sqrt{\\alpha_{t}}x_{t-1} + \\sqrt{1-\\alpha_{t}}z_{t-1}$
    """
    # Get the noise for the current batch and timestep
    noise = torch.randn_like(x0)
    
    # Get the required values from the schedules based on timestep t
    sqrt_alphas_cumprod_t = sqrt_alphas_cumprod[t].view(-1, 1, 1, 1)
    sqrt_one_minus_alphas_cumprod_t = sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1)
    
    # Equation: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * noise
    xt = sqrt_alphas_cumprod_t * x0 + sqrt_one_minus_alphas_cumprod_t * noise
    
    return xt, noise

def denoising_step(x_t, t, model, alphas, alphas_cumprod, betas):
    """
    Takes a noisy image `x_t` at timestep `t` and denoises it one step to produce `x_{t-1}`,
    using the predicted noise from the model and the reverse sampling formula.
    """
    predicted_noise = model(x_t, t)
    
    alpha_t = alphas[t].view(-1, 1, 1, 1)
    beta_t = betas[t].view(-1, 1, 1, 1)
    alpha_bar_t = alphas_cumprod[t].view(-1, 1, 1, 1)
    
    # Get the standard deviation of the added noise
    sigma_t = torch.sqrt(beta_t)
    
    # Mean estimate for x_{t-1} given x_t and predicted noise
    mean = (1.0 / torch.sqrt(alpha_t)) * (
        x_t - ((1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)) * predicted_noise
    )
    
    # Sample from the distribution (adds noise for t > 0)
    if t[0] > 0:
        z = torch.randn_like(x_t)
        return mean + sigma_t * z
    else:
        # Last step is deterministic output
        return mean

# --- 3. Model Architecture (U-Net) ---
class TimeStepEmbedding(nn.Module):
    def __init__(self, time_dim, out_dim):
        super().__init__()
        self.time_dim = time_dim
        self.linear1 = nn.Linear(time_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)

    def forward(self, t):
        # Create a sinusoidal positional embedding for the timestep
        half_dim = self.time_dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=t.device) * -embeddings)
        embeddings = t.float()[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        
        return F.silu(self.linear1(embeddings))

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.time_proj = nn.Linear(time_dim, out_channels)
        
        # Skip connection
        self.residual = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, t):
        t_proj = self.time_proj(F.silu(t))[:, :, None, None]
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + t_proj
        h = F.silu(self.norm2(self.conv2(h))) + self.residual(x)
        return h

class UNetStage(nn.Module):
    def __init__(self, c_in, c_out, time_dim, downsample):
        super().__init__()
        self.res1 = ResidualBlock(c_in, c_out, time_dim)
        self.res2 = ResidualBlock(c_out, c_out, time_dim)
        self.downsample = downsample
        if downsample:
            self.pool = nn.MaxPool2d(2)
        else:
            # upsample is not used as interpolation is done outside
            self.upsample = nn.Identity()

    def forward(self, x, timesteps):
        x = self.res1(x, timesteps)
        x = self.res2(x, timesteps)
        if self.downsample:
            return self.pool(x), x
        else:
            return x

class DiffusionUNet(nn.Module):
    """
    A simplified UNet-like architecture for diffusion-style models
    using time-step conditioning. 
    """
    def __init__(
        self,
        img_channels: int = 3,
        time_dim: int = 128,
        channel_sequence: Sequence[int] = (64, 128, 256)
    ):
        super().__init__()
        self.time_dim = time_dim

        self.time_embed = TimeStepEmbedding(time_dim, time_dim)

        # Initial convolution stem
        self.stem = nn.Conv2d(img_channels, channel_sequence[0], kernel_size=3, padding=1)

        # Down path (encoder)
        self.down_blocks = nn.ModuleList()
        for i in range(len(channel_sequence) - 1):
            c_in = channel_sequence[i]
            c_out = channel_sequence[i+1]
            self.down_blocks.append(UNetStage(c_in, c_out, time_dim, downsample=True))

        # Bottleneck (middle part of the U)
        self.bottleneck = ResidualBlock(channel_sequence[-1], channel_sequence[-1], time_dim)

        # Up path (decoder) - with skip connections
        self.up_blocks = nn.ModuleList()
        for i in range(len(channel_sequence) - 1, 0, -1):
            c_in = channel_sequence[i] + channel_sequence[i] # Because of skip connection concatenation
            c_out = channel_sequence[i-1]
            self.up_blocks.append(UNetStage(c_in, c_out, time_dim, downsample=False))

        # Final convolution
        self.head = nn.Conv2d(channel_sequence[0] * 2, img_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        # Get time embedding
        t_embed = self.time_embed(timesteps)

        # Encoder path
        skips = []
        h = self.stem(x)
        for down_block in self.down_blocks:
            h, skip = down_block(h, t_embed)
            skips.append(skip)

        # Bottleneck
        h = self.bottleneck(h, t_embed)

        # Decoder path with skip connections
        for up_block, skip in zip(self.up_blocks, reversed(skips)):
            # Upsample h to match the size of the skip connection
            h = F.interpolate(h, size=skip.shape[2:], mode='bilinear', align_corners=False)
            # Concatenate h with the skip connection
            h = torch.cat([h, skip], dim=1)
            # Pass the concatenated tensor to the up-block
            h = up_block(h, t_embed)
        
        # Output layer
        # The final head needs a tensor with 64 * 2 channels
        # Concatenate the output of the last up_block with the first skip connection
        h = torch.cat([h, skips[0]], dim=1)
        return self.head(h)

def plot_images(images, title="Generated Images"):
    """Plots a list of images in a grid."""
    fig, axes = plt.subplots(1, len(images), figsize=(len(images) * 2, 2))
    if len(images) == 1:
        axes = [axes]

    for ax, img_tensor in zip(axes, images):
        # Denormalize and convert to numpy for plotting
        img_np = (img_tensor.cpu().numpy().transpose(1, 2, 0) + 1) / 2
        img_np = np.clip(img_np, 0, 1)
        ax.imshow(img_np)
        ax.axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

def train():
    # Data Loading
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    ])
    dataset = FlowerDataset(root_dir="./flower_data/train", img_size=IMAGE_SIZE, transform=transform)
    if len(dataset) == 0:
        print("Dataset is empty. Skipping training.")
        return
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Model, Optimizer, and Loss Function
    model = DiffusionUNet(img_channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    # Get noise schedules
    betas, alphas, alphas_cumprod, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod = noise_schedule(T)

    for epoch in range(NO_EPOCHS):
        epoch_loss = 0.0
        for batch in dataloader:
            batch = batch.to(device)

            # Sample a random timestep for each image in the batch
            t = torch.randint(0, T, (batch.shape[0],), device=device).long()
            
            # Add noise to the clean images
            batch_noisy, noise = forward_diffusion_sample(batch, t, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod)
            
            # Predict the noise
            predicted_noise = model(batch_noisy, t)
            
            # Calculate loss and update model
            loss = F.mse_loss(noise, predicted_noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
        
        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{NO_EPOCHS}, Loss: {avg_epoch_loss:.4f}")

    # Save the trained model
    torch.save(model.state_dict(), 'diffusion_model.pth')
    print("Training finished. Model saved as 'diffusion_model.pth'.")
    
def generate_images(num_images=1, show_every=50):
    if not os.path.exists('diffusion_model.pth'):
        print("Model weights not found. Please train the model first.")
        return
        
    model = DiffusionUNet(img_channels=3).to(device)
    model.load_state_dict(torch.load('diffusion_model.pth', map_location=device))
    model.eval()

    betas, alphas, alphas_cumprod, _, _ = noise_schedule(T)

    generated_images_list = []
    
    # Start with pure noise
    img = torch.randn((num_images, 3, IMAGE_SIZE, IMAGE_SIZE), device=device)
    
    with torch.no_grad():
        # Denoise step-by-step from T down to 0
        for i in reversed(range(T)):
            t_tensor = torch.full((num_images,), i, dtype=torch.long, device=device)
            img = denoising_step(img, t_tensor, model, alphas, alphas_cumprod, betas)
            
            # Plot intermediate steps to show the generation process
            if (i + 1) % show_every == 0 or i == 0:
                plot_images(img, title=f"Generation Step: {T-i}/{T}")

    print("Image generation complete.")

if __name__ == "__main__":
    if Path('./flower_data/train').exists():
        train()
        generate_images(num_images=4)
    else:
        print("Please provide the 'flower_data/train' directory to start training.")
        print("If you have already trained the model, you can run `python -c 'import diffusion_model; diffusion_model.generate_images(num_images=4)'` to generate images.")
