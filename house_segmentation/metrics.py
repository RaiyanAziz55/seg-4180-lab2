import torch


def iou_score(logits, masks, threshold=0.5, eps=1e-7):
    preds = torch.sigmoid(logits) >= threshold
    targets = masks >= 0.5
    intersection = (preds & targets).sum().float()
    union = (preds | targets).sum().float()
    return ((intersection + eps) / (union + eps)).item()


def dice_score(logits, masks, threshold=0.5, eps=1e-7):
    preds = torch.sigmoid(logits) >= threshold
    targets = masks >= 0.5
    intersection = (preds & targets).sum().float()
    total = preds.sum().float() + targets.sum().float()
    return ((2 * intersection + eps) / (total + eps)).item()
