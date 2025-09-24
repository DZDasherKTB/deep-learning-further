import torch
import torch.nn as nn
from torchvision.models import resnet50, resnet101, ResNet50_Weights, ResNet101_Weights
from Roi_Pool import roi_pool_manual
import torch.nn.functional as F

def get_resnet_backbone(depth = 50):
  if depth == 50:
      resnet = resnet50(weights=ResNet50_Weights.DEFAULT)
  else:
      resnet = resnet101(weights=ResNet101_Weights.DEFAULT)
  # Freeze until layer3, fine-tune layer4
  for name, param in resnet.named_parameters():
      if "layer4" not in name:
          param.requires_grad = False
  backbone = nn.Sequential(
    resnet.conv1,
    resnet.bn1,
    resnet.relu,
    resnet.maxpool,
    resnet.layer1,
    resnet.layer2,
    resnet.layer3,
    resnet.layer4,    
  )
  return backbone

class FastRCNN(nn.Module):
  def __init__(self, backbone, num_classes, roi_output_size=(7,7)):
    super().__init__()
    self.backbone = get_resnet_backbone(backbone)
    self.spatial_scale = 1/32
    self.roi_output_size = roi_output_size    
    in_features = 2048 * 7 * 7    
    self.fc1 = nn.Linear(in_features,1024)
    self.fc2 = nn.Linear(1024,1024)
    
    self.classifier = nn.Linear(1024, num_classes)
    self.bbox_regressor = nn.Linear(1024,num_classes * 4)
  
  def forward(self, images, rois, roi_indices):
    feats = self.backbone(images)
    pooled = roi_pool_manual(feats, rois, roi_indices, self.roi_output_size, self.spatial_scale)
    
    x = pooled.view(pooled.size(0),-1)
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    
    class_logits = self.classifier(x)
    bbox_deltas = self.bbox_regressor(x)
    
    return class_logits, bbox_deltas
