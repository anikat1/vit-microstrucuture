import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'train_simple'))
import glob
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
#from src.arch import UNETR, MAE
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import argparse
import yaml
from pathlib import Path
import random
from datetime import timedelta
import time
import csv
import csv
from src.dataloaders.unetr.datamodule import NativePytorchDataModule
from monai.networks.nets import UNETR
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import Activations, AsDiscrete, Compose
from monai.data import decollate_batch
from src.utils.lr_scheduler import LinearWarmupCosineAnnealingLR
from functools import partial
from src.utils.metrics import FocalLoss


# For SAM - assuming segment_anything is installed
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
        self.unetr.patch_embed.load_state_dict(sam.image_encoder.patch_embed.state_dict())
        self.unetr.pos_embed.data.copy_(sam.image_encoder.pos_embed.data)
        for i, block in enumerate(self.unetr.blocks):
            block.load_state_dict(sam.image_encoder.blocks[i].state_dict())
        
        # Freeze the encoder (patch_embed, pos_embed, blocks)
        for param in self.unetr.patch_embed.parameters():
            param.requires_grad = False
        self.unetr.pos_embed.requires_grad = False
        for block in self.unetr.blocks:
            for param in block.parameters():
                param.requires_grad = False

    def forward(self, x):
        return self.unetr(x)

def patchify(data, patch_size, twoD):
    batch_size = data.shape[0]
    num_channels = data.shape[1]
    dim_x = data.shape[2]
    dim_y = data.shape[3]
    if not twoD:
        dim_z = data.shape[4]
    num_patches_x = dim_x // patch_size
    num_patches_y = dim_y // patch_size
    if not twoD:
        num_patches_z = dim_z // patch_size
    if twoD:
        patchified_pixel_values = data.reshape(batch_size, num_channels, num_patches_x, patch_size, num_patches_y, patch_size)
        patchified_pixel_values = torch.einsum("nchpwq->nhwpqc", patchified_pixel_values)
        patchified_pixel_values = patchified_pixel_values.reshape( batch_size, num_patches_x * num_patches_y, patch_size**2 * num_channels)
    else:
        patchified_pixel_values = data.reshape(batch_size, num_channels, num_patches_x, patch_size, num_patches_y, patch_size, num_patches_z, patch_size)
        patchified_pixel_values = torch.einsum("nchpwqdr->nhwdpqrc", patchified_pixel_values)
        patchified_pixel_values = patchified_pixel_values.reshape( batch_size, num_patches_x * num_patches_y * num_patches_z, patch_size**3 * num_channels)
    return patchified_pixel_values

def unpatchify(patchified_pixel_values,data, patch_size, twoD):
    if twoD:
        original_x, original_y = data.shape[2], data.shape[3]
    else:
        original_x, original_y, original_z = data.shape[2], data.shape[3], data.shape[4]

    num_patches_x = original_x // patch_size
    num_patches_y = original_y // patch_size
    if not twoD:
        num_patches_z = original_z // patch_size
    
    batch_size = patchified_pixel_values.shape[0]
    num_channels = data.shape[1]
    if twoD:
        patchified_pixel_values = patchified_pixel_values.reshape(batch_size, num_patches_x, num_patches_y, patch_size, patch_size, num_channels)
        patchified_pixel_values = torch.einsum("nhwpqc->nchpwq", patchified_pixel_values)
        pixel_values = patchified_pixel_values.reshape(batch_size, num_channels, num_patches_x*patch_size, num_patches_y*patch_size)
    else:
        patchified_pixel_values = patchified_pixel_values.reshape(batch_size, num_patches_x, num_patches_y, num_patches_z, patch_size, patch_size, patch_size, num_channels)
        patchified_pixel_values = torch.einsum("nhwdpqrc->nchpwqdr", patchified_pixel_values)
        pixel_values = patchified_pixel_values.reshape(batch_size, num_channels, num_patches_x*patch_size, num_patches_y*patch_size, num_patches_z*patch_size)
    return pixel_values

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='../configs/sam/base_config.yaml')
    parser.add_argument('--local_rank', type=int, default=0)
    args = parser.parse_args()
    
    # Check if running in distributed mode
    is_distributed = 'RANK' in os.environ and 'WORLD_SIZE' in os.environ
    
    if is_distributed:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', timeout=timedelta(seconds=3600))
        device = torch.device('cuda', local_rank)
        torch.cuda.empty_cache()
    else:
        local_rank = args.local_rank
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
        torch.cuda.empty_cache()
    
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load decoder_type
    decoder_type = config.get('decoder_type', 'unetr')
    
    # Load params from config
    tile_size = tuple(config['model']['net']['init_args']['tile_size'])
    patch_size = config['model']['net']['init_args']['patch_size']
    in_chans = config['data']['num_channels_used']['input']
    num_classes = config['data']['num_classes']
    batch_size = config['data']['batch_size']
    embed_dim = config['model']['net']['init_args']['embed_dim']
    depth = config['model']['net']['init_args']['depth']
    num_heads = config['model']['net']['init_args']['num_heads']
    mlp_ratio = config['model']['net']['init_args']['mlp_ratio']
    drop_rate = config['model']['net']['init_args']['drop_rate']
    feature_size = config['model']['net']['init_args']['feature_size']
    #skip_connection = config['model']['net']['init_args']['skip_connection']
    
    #load data paths from config
    dict_root_dirs = config['data']['dict_root_dirs']
    dict_start_idx = config['data']['dict_start_idx']
    dict_end_idx = config['data']['dict_end_idx']
    dict_buffer_sizes = config['data']['dict_buffer_sizes']
    num_workers = config['data']['num_workers']
    pin_memory = config['data']['pin_memory']
    single_channel = config['data']['single_channel']
    num_channels_available = config['data']['num_channels_available']
    num_channels_used = config['data']['num_channels_used']

    twoD = config['model']['net']['init_args']['twoD']

    tile_size_x = tile_size[0]
    tile_size_y = tile_size[1]
    tile_size_z = tile_size[2]


    '''
    # Data paths
    data_root = '/lustre/orion/world-shared/nro108/anikat/dataset/xct_finetune/train'
    images_dir = os.path.join(data_root, 'imagesTr')
    labels_dir = os.path.join(data_root, 'labelsTr')
    '''

    # Checkpoint
    checkpoint_path = '/lustre/orion/world-shared/lrn075/anikat/checkpoints/finetune-sam-unetr-dice-loss'
    checkpoint_filename = 'xct_sam_unetr'
    os.makedirs(checkpoint_path, exist_ok=True)
    
    # Model params from config
    # tile_size, patch_size, etc. loaded above

    if in_chans == 1:
        max_channels = 1
    else:
        max_channels = in_chans  # Assuming single channel
    
    data_par_size = dist.get_world_size() if is_distributed else 1
    
    #3. Initialize Dataloader
    #######################################################################
    data_module = NativePytorchDataModule(dict_root_dirs=dict_root_dirs,
        dict_start_idx=dict_start_idx,
        dict_end_idx=dict_end_idx,
        dict_buffer_sizes=dict_buffer_sizes,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        data_par_size = data_par_size,
        num_channels_available = num_channels_available,
        num_channels_used = num_channels_used,
        tile_size_x = tile_size_x,
        tile_size_y = tile_size_y,
        tile_size_z = tile_size_z,
        twoD = twoD,
        return_label = True,
        single_channel = single_channel,
    ).to(device)

    data_module.setup()

    dataloader = data_module.train_dataloader()
    
    # Model
    if decoder_type == "unetr":
        model = UNETR(
            spatial_dims=3,
            in_channels=max_channels,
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
                'in_channels': max_channels,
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
    
    model = model.to(device)
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    

    # Scheduler params (adjust as needed)
    warmup_steps = 100  # Warmup steps
    max_steps = 10000   # Total training steps (adjust based on epochs and batches)
    warmup_start_lr = 1e-6
    eta_min = 1e-6

    scheduler = LinearWarmupCosineAnnealingLR(optimizer, warmup_steps, max_steps, warmup_start_lr, eta_min)
    
    # Loss
    #criterion = FocalLoss(gamma=2.0, alpha=[0.1, 0.3, 0.3, 0.9], num_classes=num_classes)
    criterion = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-6)
    
    # Metrics
    dice_metric = DiceMetric(include_background=True, reduction="none", num_classes=num_classes)
    
    # Resume from checkpoint if exists
    start_epoch = 0
    csv_path = os.path.join(checkpoint_path, f'{checkpoint_filename}_losses.csv')
    if os.path.exists(os.path.join(checkpoint_path, f'{checkpoint_filename}_latest.pth')):
        checkpoint = torch.load(os.path.join(checkpoint_path, f'{checkpoint_filename}_latest.pth'))
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        epoch_losses = checkpoint.get('epoch_losses', [])
        epoch_dices = checkpoint.get('epoch_dices', [])
        if local_rank == 0 or not is_distributed:
            print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    model.train()
    if start_epoch == 0:
        epoch_losses = []
        epoch_dices = []
    try:
        for epoch in range(start_epoch, 100):
            epoch_loss = 0
            epoch_dice_per_class = [0] * num_classes
            num_batches = 0
            for batch_idx, (img, lbl) in enumerate(dataloader):
                img, lbl = img.to(device),lbl.to(device)
                optimizer.zero_grad()
                output = model(img)
                loss = criterion(output, lbl)
                loss.backward()
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()
                
                # Compute Dice per class
                pred = torch.argmax(output, dim=1, keepdim=True)  # [B, 1, D, H, W]
                dice_per_class = dice_metric(pred, lbl.unsqueeze(1))  # [B, C]
                dice_per_class = torch.nan_to_num(dice_per_class, nan=0.0)  # Replace NaN with 0
                C = dice_per_class.shape[1]
                dice_per_class = dice_per_class.mean(dim=0)  # [C]
                for i in range(C):
                    if i < num_classes:
                        epoch_dice_per_class[i] += dice_per_class[i].item()
                
                num_batches += 1
            avg_epoch_loss = epoch_loss / num_batches
            avg_epoch_dice_per_class = [x / num_batches for x in epoch_dice_per_class]
            epoch_losses.append(avg_epoch_loss)
            epoch_dices.append(avg_epoch_dice_per_class)
            if local_rank == 0 or not is_distributed:
                print(f"Epoch {epoch}, Loss: {avg_epoch_loss}, Dice per class: {avg_epoch_dice_per_class}")
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.module.state_dict() if is_distributed else model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epoch_losses': epoch_losses,
                'epoch_dices': epoch_dices,
            }
            torch.save(checkpoint, os.path.join(checkpoint_path, f'{checkpoint_filename}_latest.pth'))
            
            # Append to CSV
            with open(csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                if epoch == 0 and start_epoch == 0:
                    writer.writerow(['epoch', 'loss'] + [f'dice_class_{i}' for i in range(num_classes)])
                writer.writerow([epoch, avg_epoch_loss] + avg_epoch_dice_per_class)
    except Exception as e:
        print(f"Error during training: {e}")
        if local_rank == 0 or not is_distributed:
            print("Saving model checkpoint before exit")
            state_dict = model.module.state_dict() if is_distributed else model.state_dict()
            torch.save(state_dict, os.path.join(checkpoint_path, f'{checkpoint_filename}_error.pth'))
        raise
    
    # Save model
    if local_rank == 0 or not is_distributed:
        state_dict = model.module.state_dict() if is_distributed else model.state_dict()
        torch.save(state_dict, os.path.join(checkpoint_path, f'{checkpoint_filename}.pth'))

if __name__ == "__main__":
    main()