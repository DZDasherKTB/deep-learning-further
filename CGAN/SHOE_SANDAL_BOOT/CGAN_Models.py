import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
  def __init__(self,latent_dim=100,n_classes = 3,embedding_dim = 50):
    super(Generator, self).__init__()
    self.label_emb = nn.Embedding(n_classes, embedding_dim)

    self.label_dense = nn.Linear(embedding_dim, 25 * 33)
    
    self.latent_dense = nn.Linear(latent_dim, 128*25*33)
    
    self.leaky_relu = nn.LeakyReLU(0.2,inplace=True)
    
    self.conv_blocks = nn.Sequential(
        # First upsample
        nn.ConvTranspose2d(129, 128, kernel_size=4, stride=2, padding=1),  # 25x33 -> 50x66
        nn.LeakyReLU(0.2, inplace=True),
        # Second upsample
        nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),   # 50x66 -> 100x132
        nn.LeakyReLU(0.2, inplace=True),
        # Final crop and output to 3 channels
        nn.Conv2d(64, 3, kernel_size=3, stride=1, padding=1),              # keep 100x132
        nn.Tanh()
        )
  
  def forward(self,noise,labels):
    label_emb = self.label_emb(labels)  # (batch_size, embedding_dim)
    label_img = self.label_dense(label_emb).view(-1,1,25,33)
    
    x = self.latent_dense(noise)  # (batch_size, 128*25*33)
    x = self.leaky_relu(x)

    x = x.view(-1, 128, 25, 33)
    x = torch.cat((x, label_img), dim=1)  # Concatenate along channel dimension
    out = self.conv_blocks(x)  # (batch_size, 3, 200, 260)
    
    return out[:, :, :, :130]


class Discriminator(nn.Module):
  def __init__(self, img_shape=(3,100,130), n_classes=3, embed_dim=50):
    super().__init__()
    channels, height, width = img_shape
    
    self.label_emb = nn.Embedding(n_classes, embed_dim)
    self.label_dense = nn.Linear(embed_dim, height*width)
    
    self.conv1 = nn.Conv2d(channels + 1, 128, kernel_size=4, stride=2, padding=1)  # (3+1)x100x130 -> 128x50x65
    self.conv2 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1) # 128x50x65 -> 128x25x33
    
    def conv_out_size(size, kernel_size=3, stride=2, padding=1):
            return (size + 2*padding - kernel_size) // stride + 1
    h_out = conv_out_size(conv_out_size(height))
    w_out = conv_out_size(conv_out_size(width))
    flat_size = 128 * h_out * w_out
    
    self.dropout = nn.Dropout(0.4)
    self.fc = nn.Linear(flat_size, 1)
  
  def forward(self, img, labels):
    label_emb = self.label_emb(labels)                          # (N, embed_dim)
    label_img = self.label_dense(label_emb)                     # (N, H*W)
    label_img = label_img.view(labels.size(0), 1, img.size(2), img.size(3))  # (N, 1, H, W)
    
    # Concatenate along channels
    x = torch.cat([img, label_img], dim=1)  # (N, C+1, H, W)
    
    x = F.leaky_relu(self.conv1(x), 0.2)
    x = F.leaky_relu(self.conv2(x), 0.2)
    
    x = torch.flatten(x, 1)
    x = self.dropout(x)
    x = torch.sigmoid(self.fc(x))
    return x
  
class CGAN(nn.Module):
    def __init__(self, generator, discriminator):
        super(CGAN, self).__init__()
        self.generator = generator
        self.discriminator = discriminator
        
    def forward(self, noise, labels):
        # Generate fake images
        fake_images = self.generator(noise, labels)
        # Classify fake images
        validity = self.discriminator(fake_images, labels)
        return validity
