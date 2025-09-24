import torch
import torch.nn as nn
import torch.nn.functional as F

class Decoder(nn.Module):
  def __init__(self, low_level_channels, num_classes):
    super().__init__()
    self.low_level_proj = nn.Sequential(
      nn.Conv2d(in_channels=low_level_channels, out_channels=48, kernel_size=1),
      nn.BatchNorm2d(48),
      nn.ReLU()
    )

    self.final = nn.Sequential(
      nn.Conv2d(48 + 256, 256, kernel_size=3, padding=1),
      nn.BatchNorm2d(256),
      nn.ReLU(),

      nn.Conv2d(256, 256, kernel_size=3, padding=1),
      nn.BatchNorm2d(256),
      nn.ReLU(),

      nn.Conv2d(256, num_classes, kernel_size=1)
    )

  def forward(self, low_level_feat, x):
    low_level_feat = self.low_level_proj(low_level_feat)
    x = F.interpolate(x, size=low_level_feat.shape[2:], mode='bilinear', align_corners=False)
    x = torch.cat([x, low_level_feat], dim=1)
    return self.final(x)
