import torch
import torch.nn.functional as F

def roi_pool_manual(features, rois, roi_indices, output_size=(7, 7), spatial_scaling=1/32):
    """
    Manual ROI Pooling (Fast R-CNN style). Handles batched feature maps.

    Args:
        features (Tensor): [B, C, H, W] - feature maps
        rois (Tensor): [R, 4] - ROIs in original image coords
        roi_indices (Tensor): [R] - index of image per ROI (0 to B-1)
        output_size (tuple): output pooled size (h, w)
        spatial_scaling (float): scaling from image to feature map

    Returns:
        Tensor: [R, C, output_h, output_w] pooled features
    """

    B, C, H, W = features.shape
    R = rois.size(0)
    pooled = torch.zeros((R, C, output_size[0], output_size[1]), device=features.device)

    for i in range(R):
        batch_idx = roi_indices[i].item()  # Get scalar value safely
        roi = rois[i] * spatial_scaling
        x1, y1, x2, y2 = roi.tolist()

        x1 = max(0, min(W - 1, round(x1)))
        y1 = max(0, min(H - 1, round(y1)))
        x2 = max(0, min(W - 1, round(x2)))
        y2 = max(0, min(H - 1, round(y2)))

        if x2 <= x1 or y2 <= y1:
            continue  # Skip degenerate ROIs

        # Slice feature map and apply adaptive pooling
        roi_feat = features[batch_idx, :, y1:y2, x1:x2].unsqueeze(0)  # [1, C, h, w]
        if roi_feat.numel() == 0:
            continue

        pooled_feat = F.adaptive_max_pool2d(roi_feat, output_size)  # [1, C, h, w]
        pooled[i] = pooled_feat.squeeze(0)  # [C, h, w]

    return pooled
