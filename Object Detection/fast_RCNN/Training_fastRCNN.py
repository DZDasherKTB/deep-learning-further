import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.transforms.functional as TF

def decode_boxes(rois, deltas):
    # [dx, dy, dw, dh] -> absolute box coordinates
    widths = rois[:, 2] - rois[:, 0]
    heights = rois[:, 3] - rois[:, 1]
    ctr_x = rois[:, 0] + 0.5 * widths
    ctr_y = rois[:, 1] + 0.5 * heights

    dx = deltas[:, 0]
    dy = deltas[:, 1]
    dw = deltas[:, 2]
    dh = deltas[:, 3]

    pred_ctr_x = ctr_x + dx * widths
    pred_ctr_y = ctr_y + dy * heights
    pred_w = widths * torch.exp(dw)
    pred_h = heights * torch.exp(dh)

    pred_boxes = torch.zeros_like(deltas)
    pred_boxes[:, 0] = pred_ctr_x - 0.5 * pred_w
    pred_boxes[:, 1] = pred_ctr_y - 0.5 * pred_h
    pred_boxes[:, 2] = pred_ctr_x + 0.5 * pred_w
    pred_boxes[:, 3] = pred_ctr_y + 0.5 * pred_h
    return pred_boxes

def fast_rcnn_loss(cls_logits, bbox_deltas, roi_labels, bbox_targets, num_classes):
    """
    Computes classification + bounding box regression loss for Fast R-CNN.

    Args:
        cls_logits: [R, K] raw class scores (K = num_classes)
        bbox_deltas: [R, K * 4] predicted bbox deltas for each class
        roi_labels: [R] int labels in [0, K-1], where 0 is background
        bbox_targets: [R, 4] target bbox deltas (only valid for label > 0)
        num_classes: int, total number of classes (including background)

    Returns:
        total_loss, classification_loss, regression_loss
    """
    classification_loss = F.cross_entropy(cls_logits, roi_labels)
    fg_inds = torch.where(roi_labels>0)[0]
    roi_labels = roi_labels.view(-1)
    if len(fg_inds) == 0:
        regression_loss = torch.tensor(0.0, device=cls_logits.device)
    else:
        fg_labels = roi_labels[fg_inds]              # [N]
        fg_bbox_deltas = bbox_deltas[fg_inds]        # [N, num_classes*4]
        fg_targets = bbox_targets[fg_inds]           # [N, 4]

        # Compute indices for class-specific bbox delta
        idx = fg_labels.unsqueeze(1) * 4 + torch.arange(4, device=fg_labels.device).unsqueeze(0)  # [N, 4]

        selected_deltas = torch.gather(fg_bbox_deltas, 1, idx)  # [N, 4]

        regression_loss = F.smooth_l1_loss(selected_deltas, fg_targets)


    total_loss = classification_loss+regression_loss
    return total_loss, classification_loss, regression_loss

def visualize_predictions(image_tensor, rois, cls_logits, bbox_deltas, class_names, score_thresh=0.6):
    image_np = TF.to_pil_image(image_tensor.squeeze(0).cpu())

    scores = torch.softmax(cls_logits, dim=1)
    max_scores, labels = scores.max(dim=1)

    fg_inds = (labels > 0) & (max_scores > score_thresh)

    if fg_inds.sum() == 0:
        print("No confident detections.")
        return

    fg_rois = rois[fg_inds]
    fg_labels = labels[fg_inds]
    fg_scores = max_scores[fg_inds]

    # Get only the bbox deltas of predicted class
    inds = fg_labels.view(-1, 1) * 4 + torch.arange(4, device=fg_labels.device).view(1, -1)
    selected_deltas = bbox_deltas[fg_inds].gather(1, inds)


    pred_boxes = decode_boxes(fg_rois, selected_deltas)

    # Plot
    import matplotlib.patches as patches
    fig, ax = plt.subplots(1, 1, figsize=(10, 10))
    ax.imshow(image_np)

    for i in range(len(pred_boxes)):
        x1, y1, x2, y2 = pred_boxes[i].cpu().detach().numpy()
        label = class_names[fg_labels[i].item()]
        score = fg_scores[i].item()

        rect = patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)
        ax.text(x1, y1, f'{label} {score:.2f}', color='white',
                bbox=dict(facecolor='black', alpha=0.5))
    plt.axis('off')
    plt.show()