import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'train_simple'))
import torch
import torch.nn as nn
import numpy as np
import argparse
import yaml
from pathlib import Path
import csv
from monai.networks.nets import UNETR
from monai.metrics import DiceMetric, ConfusionMatrixMetric
from monai.transforms import Compose, Activations, AsDiscrete
from src.dataloaders.unetr.datamodule import NativePytorchDataModule

try:
    from segment_anything import sam_model_registry
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False
    print("segment_anything not available, using UNETR only")

class SAMUNETR(nn.Module):
    def __init__(self, sam_checkpoint, unetr_kwargs):
        super().__init__()
        # Load SAM
        sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
        
        # Create UNETR
        self.unetr = UNETR(**unetr_kwargs)
        
        # Load SAM's image_encoder weights into UNETR's encoder
        # Note: Skipping patch_embedding and pos_embed due to 2D vs 3D differences
        # self.unetr.vit.patch_embedding.load_state_dict(sam.image_encoder.patch_embed.state_dict())
        # self.unetr.vit.pos_embed.data.copy_(sam.image_encoder.pos_embed.data)
        for i, block in enumerate(self.unetr.vit.blocks):
            block.load_state_dict(sam.image_encoder.blocks[i].state_dict(), strict=False)
        
        # Freeze the encoder (patch_embed, pos_embed, blocks)
        for param in self.unetr.vit.patch_embedding.parameters():
            param.requires_grad = False
        # self.unetr.vit.pos_embed.requires_grad = False  # Not present
        for block in self.unetr.vit.blocks:
            for param in block.parameters():
                param.requires_grad = False

    def forward(self, x):
        return self.unetr(x)

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # Load config params
    checkpoint_path = config['trainer']['checkpoint_path']
    checkpoint_filename = config['trainer']['checkpoint_filename']
    tile_size = config['model']['net']['init_args']['tile_size']
    embed_dim = config['model']['net']['init_args']['embed_dim']
    depth = config['model']['net']['init_args']['depth']
    num_heads = config['model']['net']['init_args']['num_heads']
    mlp_ratio = config['model']['net']['init_args']['mlp_ratio']
    drop_path = config['model']['net']['init_args']['drop_path']
    drop_rate = config['model']['net']['init_args']['drop_rate']
    feature_size = config['model']['net']['init_args']['feature_size']
    skip_connection = config['model']['net']['init_args']['skip_connection']
    decoder_type = config['model']['net']['init_args']['decoder_type']
    decoder_embed_dim = config['model']['net']['init_args']['decoder_embed_dim']
    decoder_depth = config['model']['net']['init_args']['decoder_depth']
    decoder_num_heads = config['model']['net']['init_args']['decoder_num_heads']
    mlp_ratio_decoder = config['model']['net']['init_args']['mlp_ratio_decoder']
    mask_ratio = config['model']['net']['init_args']['mask_ratio']
    
    dict_root_dirs = config['data']['dict_root_dirs']
    dict_start_idx = config['data']['dict_start_idx']
    dict_end_idx = config['data']['dict_end_idx']
    dict_buffer_sizes = config['data']['dict_buffer_sizes']
    num_workers = config['data']['num_workers']
    pin_memory = config['data']['pin_memory']
    single_channel = config['data']['single_channel']
    num_channels_available = config['data']['num_channels_available']
    num_channels_used = config['data']['num_channels_used']
    num_classes = config['data']['num_classes']
    batch_size = config['data']['batch_size']
    twoD = config['model']['net']['init_args']['twoD']
    
    tile_size_x = tile_size[0]
    tile_size_y = tile_size[1]
    tile_size_z = tile_size[2]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Model
    if decoder_type == "unetr":
        model = UNETR(
            spatial_dims=3,
            in_channels=1,
            out_channels=num_classes,
            img_size=tile_size,
            feature_size=feature_size,
            hidden_size=embed_dim,
            mlp_dim=int(mlp_ratio * embed_dim),
            num_heads=num_heads,
            norm_name="instance",
            res_block=True,
            dropout_rate=drop_rate,
        )
    elif decoder_type == "sam":
        if SAM_AVAILABLE:
            sam_checkpoint = "/lustre/orion/world-shared/lrn075/anikat/baseline-models/sam_vit_b_01ec64.pth"
            unetr_kwargs = {
                'spatial_dims': 3,
                'in_channels': 1,
                'out_channels': num_classes,
                'img_size': tile_size,
                'feature_size': feature_size,
                'hidden_size': embed_dim,
                'mlp_dim': int(mlp_ratio * embed_dim),
                'num_heads': num_heads,
                'norm_name': "instance",
                'res_block': True,
                'dropout_rate': drop_rate,
            }
            model = SAMUNETR(sam_checkpoint, unetr_kwargs)
        else:
            raise ValueError("SAM not available, but decoder_type is 'sam'")
    else:
        raise ValueError(f"Unknown decoder_type: {decoder_type}")
    
    # Load checkpoint
    checkpoint = torch.load(os.path.join(checkpoint_path, f'{checkpoint_filename}_latest.pth'), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model = model.to(device)
    model.eval()
    
    # Data
    data_module = NativePytorchDataModule(dict_root_dirs=dict_root_dirs,
        dict_start_idx=dict_start_idx,
        dict_end_idx=dict_end_idx,
        dict_buffer_sizes=dict_buffer_sizes,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        data_par_size=1,
        num_channels_available=num_channels_available,
        num_channels_used=num_channels_used,
        tile_size_x=tile_size_x,
        tile_size_y=tile_size_y,
        tile_size_z=tile_size_z,
        twoD=twoD,
        return_label=True,
        single_channel=single_channel,
    )
    data_module.setup()
    dataloader = data_module.train_dataloader() 
    
    # Metrics
    dice_metric = DiceMetric(include_background=True, reduction="none", num_classes=num_classes)
    conf_metric = ConfusionMatrixMetric(include_background=True, metric_name=["precision", "recall", "f1", "jaccard"], reduction="none")
    
    all_preds_dice = []
    all_preds_conf = []
    all_labels_dice = []
    all_labels_conf = []
    
    with torch.no_grad():
        for img, lbl in dataloader:
            img, lbl = img.to(device), lbl.to(device)
            output = model(img)
            # output: [B, C, D, H, W], lbl: [B, 1, D, H, W]
            
            # For Dice: use softmax output and one-hot labels
            pred_softmax = torch.softmax(output, dim=1)  # [B, C, D, H, W]
            lbl_squeezed = lbl.squeeze(1).long()  # [B, D, H, W]
            label_onehot = torch.nn.functional.one_hot(lbl_squeezed, num_classes=num_classes)  # [B, D, H, W, C]
            label_onehot = label_onehot.permute(0, 4, 1, 2, 3).float()  # [B, C, D, H, W]
            
            # For confusion matrix: use argmax pred and one-hot both
            pred_argmax = torch.argmax(output, dim=1)  # [B, D, H, W]
            pred_onehot = torch.nn.functional.one_hot(pred_argmax, num_classes=num_classes)  # [B, D, H, W, C]
            pred_onehot = pred_onehot.permute(0, 4, 1, 2, 3).float()  # [B, C, D, H, W]
            
            #print(f"Pred_onehot shape: {pred_onehot.shape}, Label_onehot shape: {label_onehot.shape}")
            
            all_preds_dice.append(pred_softmax.cpu())
            all_preds_conf.append(pred_onehot.cpu())
            all_labels_dice.append(label_onehot.cpu())
            all_labels_conf.append(label_onehot.cpu())
    
    # Concatenate all batches
    all_preds_dice = torch.cat(all_preds_dice, dim=0)  # [N, C, D, H, W]
    all_labels_dice = torch.cat(all_labels_dice, dim=0)  # [N, C, D, H, W]
    all_preds_conf = torch.cat(all_preds_conf, dim=0)  # [N, C, D, H, W]
    all_labels_conf = torch.cat(all_labels_conf, dim=0)  # [N, C, D, H, W]
    
    # Compute Dice per class
    dice_per_class = []
    for c in range(num_classes):
        pred_c = all_preds_dice[:, c].flatten()
        label_c = all_labels_dice[:, c].flatten()
        intersection = (pred_c * label_c).sum()
        dice = (2 * intersection + 1e-8) / (pred_c.sum() + label_c.sum() + 1e-8)
        dice_per_class.append(dice.item())
    dice_per_class = torch.tensor(dice_per_class)
    
    # Compute TP, FP, FN per class from one-hot predictions/labels
    tp = []
    fp = []
    fn = []
    for c in range(num_classes):
        pred_c = all_preds_conf[:, c].flatten()
        label_c = all_labels_conf[:, c].flatten()
        tp.append((pred_c * label_c).sum().item())
        fp.append((pred_c * (1 - label_c)).sum().item())
        fn.append(((1 - pred_c) * label_c).sum().item())
    
    tp = torch.tensor(tp)
    fp = torch.tensor(fp)
    fn = torch.tensor(fn)
    
    # Compute metrics from confusion matrix
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    jaccard_scores = tp / (tp + fp + fn + 1e-8)
    
    print(f"precision:{precision.size()}, recall:{recall.size()}, f1:{f1.size()}, jaccard:{jaccard_scores.size()}")
    
    # Means
    mean_dice = dice_per_class.mean().item()
    mean_jaccard = jaccard_scores.mean().item()
    mean_precision = precision.mean().item()
    mean_recall = recall.mean().item()
    mean_f1 = f1.mean().item()
    
    # Print results
    print("Per-class metrics:")
    for i in range(num_classes):
        print(f"Class {i}: Dice={dice_per_class[i].item():.4f}, IoU={jaccard_scores[i].item():.4f}, Precision={precision[i].item():.4f}, Recall={recall[i].item():.4f}, F1={f1[i].item():.4f}")
    
    print("\nMean metrics:")
    print(f"Mean Dice: {mean_dice:.4f}")
    print(f"Mean IoU: {mean_jaccard:.4f}")
    print(f"Mean Precision: {mean_precision:.4f}")
    print(f"Mean Recall: {mean_recall:.4f}")
    print(f"Mean F1: {mean_f1:.4f}")
    
    # Save to CSV
    with open(os.path.join(checkpoint_path, f'{checkpoint_filename}_test_metrics.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Class', 'Dice', 'IoU', 'Precision', 'Recall', 'F1'])
        for i in range(num_classes):
            writer.writerow([i, dice_per_class[i].item(), jaccard_scores[i].item(), precision[i].item(), recall[i].item(), f1[i].item()])
        writer.writerow(['Mean', mean_dice, mean_jaccard, mean_precision, mean_recall, mean_f1])

if __name__ == "__main__":
    main()