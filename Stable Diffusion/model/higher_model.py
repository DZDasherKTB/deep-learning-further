import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from torch.utils.checkpoint import checkpoint

class ResnetBlock(nn.Module):
  def __init__(self,in_channels, out_channels, time_emb_dim = 512):
    super().__init__()
    self.group_norm1 = nn.GroupNorm(32,in_channels)
    self.conv1 = nn.Conv2d(in_channels,out_channels, kernel_size = 3, padding=1)
    self.act1 = nn.SiLU()
    
    self.group_norm2 = nn.GroupNorm(32, out_channels)
    self.conv2 = nn.Conv2d(out_channels, out_channels,kernel_size=3,padding=1)
    self.act2 = nn.SiLU()
    
    self.time_proj = nn.Linear(time_emb_dim, out_channels)
    
    self.residual_conv = nn.Conv2d(in_channels, out_channels, 1) if in_channels!=out_channels else  nn.Identity()
  
  def forward(self, x, time_emb):
    #x: batch, in_channels, height, width
    residual = self.residual_conv(x)
    x = self.act1(self.group_norm1(x))
    x = self.conv1(x)
    
    time_bias = self.time_proj(self.act1(time_emb))
    x = x+ time_bias.unsqueeze(-1).unsqueeze(-1)
    x = self.act2(self.group_norm2(x))
    x = self.conv2(x)
    return x + residual
  

class CrossAttentionBlock(nn.Module):
    def __init__(self, query_dim, context_dim, num_heads, inner_dim=None):
        super().__init__()
        if inner_dim is None:
            inner_dim = query_dim
        
        self.num_heads = num_heads
        self.scale = inner_dim ** -0.5

        self.to_q = nn.Linear(query_dim, inner_dim, bias=False)
        self.to_k = nn.Linear(context_dim, inner_dim, bias=False)
        self.to_v = nn.Linear(context_dim, inner_dim, bias=False)
        
        self.to_out = nn.Linear(inner_dim, query_dim)

    def forward(self, x, context):
        # x: (batch, height * width, query_dim) - Reshaped latent
        # context: (batch, seq_len, context_dim) - Text embeddings
        
        q = self.to_q(x)
        k = self.to_k(context)
        v = self.to_v(context)
        
        # Reshape for multi-head attention
        q = q.view(q.shape[0], q.shape[1], self.num_heads, -1).transpose(1, 2)
        k = k.view(k.shape[0], k.shape[1], self.num_heads, -1).transpose(1, 2)
        v = v.view(v.shape[0], v.shape[1], self.num_heads, -1).transpose(1, 2)

        # Attention mechanism
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attention_probs = F.softmax(attention_scores, dim=-1)
        
        output = torch.matmul(attention_probs, v)
        output = output.transpose(1, 2).contiguous().view(x.shape[0], x.shape[1], -1)
        
        return self.to_out(output)
      
class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, num_heads, context_dim=768, has_attention=True):
        super().__init__()
        self.has_attention = has_attention
        
        # We now have TWO ResNet/Attention pairs per block for more depth
        self.resnet1 = ResnetBlock(in_channels, out_channels, time_emb_dim)
        self.resnet2 = ResnetBlock(out_channels, out_channels, time_emb_dim)
        
        if has_attention:
            self.attention = CrossAttentionBlock(query_dim=out_channels, context_dim=context_dim, num_heads=num_heads)
        else:
            self.attention = None
            
        self.downsampler = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
    
    def forward(self, x, time_emb, text_emb):
        x = self.resnet1(x, time_emb)
        if self.has_attention:
            # Reshape and apply attention
            b, c, h, w = x.shape
            x_reshaped = x.view(b, c, h * w).permute(0, 2, 1)
            attn_output = self.attention(x_reshaped, text_emb)
            x = attn_output.permute(0, 2, 1).view(b, c, h, w) + x

        x = self.resnet2(x, time_emb)
        
        skip_connection = x
        downsampled_latent = self.downsampler(x)
        return downsampled_latent, skip_connection

class MidBlock(nn.Module):
    def __init__(self, in_channels, time_emb_dim, num_heads, context_dim=768):
        super().__init__()
        self.resnet1 = ResnetBlock(in_channels, in_channels, time_emb_dim)
        self.attention = CrossAttentionBlock(query_dim=in_channels, context_dim=context_dim, num_heads=num_heads) 
        self.resnet2 = ResnetBlock(in_channels, in_channels, time_emb_dim)

    def forward(self, x, time_emb, text_emb):
        x = self.resnet1(x, time_emb)
        
        b, c, h, w = x.shape
        x_reshaped = x.view(b, c, h * w).permute(0, 2, 1)
        attn_output = self.attention(x_reshaped, text_emb)
        x = attn_output.permute(0, 2, 1).view(b, c, h, w) + x
        
        x = self.resnet2(x, time_emb)
        return x

class UpBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, time_emb_dim, num_heads, context_dim=768, has_attention=True):
        super().__init__()
        self.has_attention = has_attention
        self.upsampler = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        
        resnet_in_channels = out_channels + skip_channels
        self.resnet1 = ResnetBlock(resnet_in_channels, out_channels, time_emb_dim)
        self.resnet2 = ResnetBlock(out_channels, out_channels, time_emb_dim)

        if has_attention:
            self.attention = CrossAttentionBlock(query_dim=out_channels, context_dim=context_dim, num_heads=num_heads)
        else:
            self.attention = None

    def forward(self, x, skip_connection, time_emb, text_emb):
        x = self.upsampler(x)
        x = torch.cat([x, skip_connection], dim=1)
        
        x = self.resnet1(x, time_emb)
        if self.has_attention:
            b, c, h, w = x.shape
            x_reshaped = x.view(b, c, h * w).permute(0, 2, 1)
            attn_output = self.attention(x_reshaped, text_emb)
            x = attn_output.permute(0, 2, 1).view(b, c, h, w) + x
            
        x = self.resnet2(x, time_emb)
        return x
      
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        
        return embeddings.to(torch.float16)
      
class ConditionalUNet(nn.Module):
    def __init__(
        self,
        in_channels=4,
        out_channels=4,
        time_emb_dim=512,
        num_heads=8, 
        context_dim=768,
        block_channels=(256, 512, 1024) 
    ):
        super().__init__()
        self.enable_gradient_checkpointing = True
        self.time_embedding = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        self.init_conv = nn.Conv2d(in_channels, block_channels[0], kernel_size=3, padding=1)
        
        # --- Downsampling Path (Encoder) ---
        self.down_blocks = nn.ModuleList()
        num_levels = len(block_channels)
        
        current_channels = block_channels[0]
        for i in range(num_levels):
            out_ch = block_channels[i]

            has_attention = True if i > 0 else False
            
            self.down_blocks.append(
                DownBlock(current_channels, out_ch, time_emb_dim, num_heads, context_dim, has_attention)
            )
            current_channels = out_ch

        # --- Bottleneck ---
        self.mid_block = MidBlock(block_channels[-1], time_emb_dim, num_heads, context_dim)
        
        # --- Upsampling Path (Decoder) ---
        self.up_blocks = nn.ModuleList()
        reversed_channels = list(reversed(block_channels))
        
        current_channels = reversed_channels[0]
        for i in range(num_levels):
            skip_ch = block_channels[num_levels - 1 - i]
            out_ch = reversed_channels[i]

            has_attention = True if i < num_levels - 1 else False

            self.up_blocks.append(
                UpBlock(current_channels, skip_ch, out_ch, time_emb_dim, num_heads, context_dim, has_attention)
            )
            current_channels = out_ch
        
        self.final_conv = nn.Conv2d(block_channels[0], out_channels, kernel_size=3, padding=1)
        
    # Inside your ConditionalUNet class

    def forward(self, noisy_latent, timestep, text_embeddings):
        t_emb = self.time_embedding(timestep)
        x = self.init_conv(noisy_latent)
        
        skip_connections = []

        # --- Downsampling ---
        for block in self.down_blocks:
            if self.training and self.enable_gradient_checkpointing:
                # Pass all required arguments to the block via checkpoint
                x, skip = checkpoint(block, x, t_emb, text_embeddings, use_reentrant=False)
            else:
                x, skip = block(x, t_emb, text_embeddings)
            skip_connections.append(skip)
        
        # --- Bottleneck ---
        if self.training and self.enable_gradient_checkpointing:
            # FIXED: Pass all required arguments to the mid_block
            x = checkpoint(self.mid_block, x, t_emb, text_embeddings, use_reentrant=False)
        else:
            x = self.mid_block(x, t_emb, text_embeddings)
        
        # --- Upsampling ---
        for block in self.up_blocks:
            skip = skip_connections.pop()
            if self.training and self.enable_gradient_checkpointing:
                # FIXED: Pass all required arguments to the up_block
                x = checkpoint(block, x, skip, t_emb, text_embeddings, use_reentrant=False)
            else:
                x = block(x, skip, t_emb, text_embeddings)
                
        predicted_noise = self.final_conv(x)
        return predicted_noise