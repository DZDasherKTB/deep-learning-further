import torch
import torch.nn.functional as F
from torchvision.ops import box_iou

image = torch.randn(1,3,224,224) #dummy image

gt_boxes = torch.tensor([[50.,60.,180.,200.]])
gt_labels = torch.tensor([2]) #dummy gt boxes and labels

rois = torch.tensor([
    [40., 55., 170., 190.],  # good overlap
    [20., 30., 100., 100.],  # poor overlap
    [60., 70., 190., 210.],  # good
    [10., 10., 50., 50.],    # bad
    [48., 58., 182., 202.]   # very close
]) #fake rois
roi_indices = torch.zeros(rois.shape[0],dtype = torch.int64)

ious = box_iou(rois, gt_boxes).squeeze() #intersection over union
roi_labels = torch.where(ious>0.5, gt_labels[0],0)

print(ious, roi_labels)
def encode_deltas(rois, gt_boxes):
  widths = rois[:, 2] - rois[:, 0]
  heights = rois[:, 3] - rois[:, 1]
  ctr_x = rois[:, 0] + 0.5*widths
  ctr_y = rois[:, 1] + 0.5*heights
  
  gt_widths = gt_boxes[:, 2] - gt_boxes[:, 0]
  gt_heights = gt_boxes[:, 3] - gt_boxes[:, 1]
  gt_ctr_x = gt_boxes[:, 0] + 0.5 * gt_widths
  gt_ctr_y = gt_boxes[:, 1] + 0.5 * gt_heights
  
  dx = (gt_ctr_x - ctr_x) / widths
  dy = (gt_ctr_y - ctr_y) / heights
  dw = torch.log(gt_widths / widths)
  dh = torch.log(gt_heights / heights)
  return torch.stack([dx, dy, dw, dh], dim=1)
#single one
gt_per_roi = gt_boxes.expand(rois.shape[0], 4)
bbox_targets = encode_deltas(rois, gt_per_roi)

from fastRCNN import FastRCNN
model = FastRCNN(50,num_classes=5)
from Training_fastRCNN import fast_rcnn_loss
'''
cls_logits , bbox_deltas = model(image, rois, roi_indices)
total_loss, cls_loss, reg_loss = fast_rcnn_loss(
    cls_logits, bbox_deltas, roi_labels, bbox_targets, num_classes=5
)

print("Classification Loss:", cls_loss.item())
print("Regression Loss:", reg_loss.item())
print("Total Loss:", total_loss.item())
'''

# multi
from torch.optim import Adam
optimizer = Adam(model.parameters(), lr=1e-3)
for epoch in range(10):
  model.train()
  
  ious = box_iou(rois, gt_boxes).squeeze()
  roi_labels = torch.where(ious > 0.5, gt_labels[0], 0)
  gt_per_roi = gt_boxes.expand(rois.shape[0], 4)
  bbox_targets = encode_deltas(rois, gt_per_roi)
  
  # Forward
  cls_logits, bbox_deltas = model(image, rois, roi_indices)

  # Loss
  total_loss, cls_loss, reg_loss = fast_rcnn_loss(
      cls_logits, bbox_deltas, roi_labels, bbox_targets, num_classes=5
  )

  # Backprop
  optimizer.zero_grad()
  total_loss.backward()
  optimizer.step()

  print(f"Epoch {epoch+1}:")
  print(f"  Classification Loss: {cls_loss.item():.4f}")
  print(f"  Regression Loss:     {reg_loss.item():.4f}")
  print(f"  Total Loss:          {total_loss.item():.4f}")
  print("-" * 40)