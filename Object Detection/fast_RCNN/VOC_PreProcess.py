import os
import torch
import numpy as np
import xml.etree.ElementTree as ET
from torch.utils.data import Dataset
from torchvision.transforms import ToTensor
import cv2
from torchvision.ops import box_iou
from Selective_Search_ROI import get_selective_search_rois  # from our previous code
import torchvision.transforms as T
from PIL import Image

VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]
CLASS_TO_IDX = {cls_name: i + 1 for i, cls_name in enumerate(VOC_CLASSES)}  # 1-20

def parse_annotation(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    labels = []
    for obj in root.findall('object'):
        name = obj.find('name').text.lower().strip()
        label = CLASS_TO_IDX[name]
        bbox = obj.find('bndbox')
        x1 = float(bbox.find('xmin').text)
        y1 = float(bbox.find('ymin').text)
        x2 = float(bbox.find('xmax').text)
        y2 = float(bbox.find('ymax').text)
        boxes.append([x1, y1, x2, y2])
        labels.append(label)
    return torch.tensor(boxes, dtype=torch.float32), torch.tensor(labels, dtype=torch.int64)

def encode_deltas(rois, gt_boxes):
    widths = rois[:, 2] - rois[:, 0]
    heights = rois[:, 3] - rois[:, 1]
    ctr_x = rois[:, 0] + 0.5 * widths
    ctr_y = rois[:, 1] + 0.5 * heights

    gt_widths = gt_boxes[:, 2] - gt_boxes[:, 0]
    gt_heights = gt_boxes[:, 3] - gt_boxes[:, 1]
    gt_ctr_x = gt_boxes[:, 0] + 0.5 * gt_widths
    gt_ctr_y = gt_boxes[:, 1] + 0.5 * gt_heights

    dx = (gt_ctr_x - ctr_x) / widths
    dy = (gt_ctr_y - ctr_y) / heights
    dw = torch.log(gt_widths / widths)
    dh = torch.log(gt_heights / heights)

    return torch.stack([dx, dy, dw, dh], dim=1)

class PascalVOCDataset(Dataset):
    def __init__(self, root_dir, image_set='train', max_rois=2000, transform=None):
        self.root_dir = root_dir
        self.image_dir = os.path.join(root_dir, 'JPEGImages')
        self.ann_dir = os.path.join(root_dir, 'Annotations')
        image_set_path = os.path.join(root_dir, 'ImageSets', 'Main', image_set + '.txt')
        self.image_ids = [line.strip() for line in open(image_set_path)]
        self.max_rois = max_rois
        self.transform = transform or T.Compose([
            T.ToPILImage(),             # Convert OpenCV/Numpy image to PIL
            T.Resize((600, 800)),       # Resize to fixed dimensions
            T.ToTensor()                # Convert to torch tensor
        ])


    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = os.path.join(self.image_dir, image_id + '.jpg')
        xml_path = os.path.join(self.ann_dir, image_id + '.xml')

        image_bgr = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image_rgb)

        gt_boxes, gt_labels = parse_annotation(xml_path)  # [num_gt, 4], [num_gt]
        rois_np, _ = get_selective_search_rois(image_path, max_rois=self.max_rois)
        rois = torch.tensor(rois_np, dtype=torch.float32)  # [R, 4]

        ious = box_iou(rois, gt_boxes)  # [R, num_gt]
        iou_vals, gt_assignments = ious.max(dim=1)
        roi_labels = torch.where(iou_vals > 0.5, gt_labels[gt_assignments], torch.tensor(0, dtype=torch.int64))
        matched_gt_boxes = gt_boxes[gt_assignments]  # [R, 4]
        bbox_targets = encode_deltas(rois, matched_gt_boxes)  # [R, 4]

        return {
            "image": image_tensor,               # [3, H, W]
            "rois": rois,                        # [R, 4]
            "roi_labels": roi_labels,            # [R]
            "bbox_targets": bbox_targets         # [R, 4]
        }

def fast_rcnn_collate_fn(batch):
    images = torch.stack([b['image'] for b in batch])  # [B, C, H, W]
    
    all_rois = []
    all_indices = []
    all_labels = []
    all_targets = []

    for i, b in enumerate(batch):
        R = b['rois'].shape[0]
        all_rois.append(b['rois'])  # [R, 4]
        all_indices.append(torch.full((R,), i, dtype=torch.int64))  # [R]
        all_labels.append(b['roi_labels'])  # [R]
        all_targets.append(b['bbox_targets'])  # [R, 4]

    rois = torch.cat(all_rois, dim=0)               # [B*R, 4]
    roi_indices = torch.cat(all_indices, dim=0)     # [B*R]
    roi_labels = torch.cat(all_labels, dim=0)       # [B*R]
    bbox_targets = torch.cat(all_targets, dim=0)    # [B*R, 4]

    return {
        "image": images,
        "rois": rois,
        "roi_indices": roi_indices,
        "roi_labels": roi_labels,
        "bbox_targets": bbox_targets
    }
