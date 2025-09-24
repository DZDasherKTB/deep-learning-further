import torch.nn as nn
import torchvision
import torch
from ASPP import ASPPCell
from Decoder import Decoder
import torch.nn.functional as F
import torchvision.models as models


class DeepLabV2(nn.Module):
  def __init__(self, num_classes):
    super(DeepLabV2,self).__init__()
    resnet = torchvision.models.resnet101(pretrained=True)
    
    self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
    self.layer1 = resnet.layer1
    self.layer2 = resnet.layer2
    self.layer3 = self._convert_to_dilated(resnet.layer3, dilation=2)
    self.layer4 = self._convert_to_dilated(resnet.layer4, dilation=4)
    self.aspp = ASPPCell(2048, 256)
    self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)
  
  def _convert_to_dilated(self, layer, dilation):
    for m in layer.modules():
      if isinstance(m, nn.Conv2d):
        if m.stride == (2, 2):
          m.stride = (1, 1)
          m.dilation = (dilation, dilation)
          m.padding = (dilation, dilation)
        elif m.kernel_size == (3, 3):
          m.dilation = (dilation, dilation)
          m.padding = (dilation, dilation)
    return layer
  
  def forward(self, x):
    input_size = x.shape[2:]
    x = self.layer0(x)
    x = self.layer1(x)
    x = self.layer2(x)
    x = self.layer3(x)
    x = self.layer4(x)

    x = self.aspp(x)
    x = self.classifier(x)
    x = F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)
    return x
  
class DeepLabV3Plus(nn.Module):
  def __init__(self, num_classes):
    super().__init__()

    resnet = models.resnet50(pretrained=True)

    # Extract layers
    self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)  # Output: 64x down
    self.layer1 = resnet.layer1  # Output: 256 channels
    self.layer2 = resnet.layer2
    self.layer3 = resnet.layer3
    self.layer4 = resnet.layer4

    self.aspp = ASPPCell(2048, 256)
    self.decoder = Decoder(low_level_channels=256, num_classes=num_classes)

  def forward(self, x):
    input_size = x.shape[2:]

    x = self.layer0(x)
    low_level_feat = self.layer1(x)       # 256 channels
    x = self.layer2(low_level_feat)
    x = self.layer3(x)
    x = self.layer4(x)

    x = self.aspp(x)
    x = self.decoder(low_level_feat, x)

    x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=False)
    return x
