# coding: utf-8

# Inference Script for Crystal UNETR

import glob
import os
import sys
import random
from datetime import timedelta
import zipfile

import pickle

import argparse
import numpy as np
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import subprocess
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

import pathlib
from einops import rearrange, repeat, reduce
from torchvision.utils import save_image
import copy

import time
from functools import partial
import csv
#from src.arch import MAE
#from src.arch import UNETR
import functools
from functools import partial

import torch.profiler
from torch.profiler import profile, record_function, ProfilerActivity

import time
#from src.utils.metrics import FocalLoss
from monai.networks.nets import UNETR
from monai.losses import DiceCELoss, DiceLoss
from monai.data import decollate_batch
from monai.transforms import Activations, AsDiscrete, Compose
from monai.metrics import DiceMetric, GeneralizedDiceScore
from monai.utils.enums import MetricReduction
from monai.inferers import sliding_window_inference

from src.dataloaders.crystal.datamodule import NativePytorchDataModule
from src.utils.utils import distributed_all_gather

import yaml
import tifffile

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
    if twoD:
        patchified_pixel_values = patchified_pixel_values.reshape(batch_size, num_patches_x, num_patches_y, patch_size, patch_size, num_channels)
        patchified_pixel_values = torch.einsum("nhwpqc->nchpwq", patchified_pixel_values)
        patchified_pixel_values = patchified_pixel_values.reshape(batch_size, num_channels, original_x, original_y)
    else:
        patchified_pixel_values = patchified_pixel_values.reshape(batch_size, num_patches_x, num_patches_y, num_patches_z, patch_size, patch_size, patch_size, num_channels)
        patchified_pixel_values = torch.einsum("nhwdpqrc->nchpwqdr", patchified_pixel_values)
        patchified_pixel_values = patchified_pixel_values.reshape(batch_size, num_channels, original_x, original_y, original_z)
    return patchified_pixel_values

def training_step(data, label, model, patch_size, twoD, criterion):
    with torch.no_grad():
        output = model(data)
        label = label.squeeze(1)  # Squeeze the channel dimension if present
        label = label.long()  # Convert to long for cross_entropy
        loss = criterion(output, label)
    
    return loss, output

def main(device, world_rank, local_rank):
    # Load config
    config_path = sys.argv[1]
    with open(config_path, 'r') as file:
        conf = yaml.safe_load(file)

    checkpoint_path = conf['trainer']['checkpoint_path']
    checkpoint_filename = conf['trainer']['checkpoint_filename_for_loading']
    inference_path = conf['trainer']['inference_path']
    num_classes = conf['model']['net']['init_args']['num_classes'] = 5  # Assuming 5 classes
    tile_size = conf['model']['net']['init_args']['tile_size']
    patch_size = conf['model']['net']['init_args']['patch_size']
    embed_dim = conf['model']['net']['init_args']['embed_dim']
    depth = conf['model']['net']['init_args']['depth']
    num_heads = conf['model']['net']['init_args']['num_heads']
    mlp_ratio = conf['model']['net']['init_args']['mlp_ratio']
    drop_path = conf['model']['net']['init_args']['drop_path']
    drop_rate = conf['model']['net']['init_args']['drop_rate']
    linear_decoder = conf['model']['net']['init_args']['linear_decoder']
    twoD = conf['model']['net']['init_args']['twoD']
    use_varemb = conf['model']['net']['init_args']['use_varemb']
    feature_size = conf['model']['net']['init_args']['feature_size']
    skip_connection = conf['model']['net']['init_args']['skip_connection']
    loss_fn = conf['model']['loss_fn']

    dict_root_dirs = conf['data']['dict_root_dirs']

    dict_start_idx = conf['data']['dict_start_idx']

    dict_end_idx = conf['data']['dict_end_idx']

    dict_buffer_sizes = conf['data']['dict_buffer_sizes']
    
    num_channels_available = conf['data']['num_channels_available']
    
    num_channels_used = conf['data']['num_channels_used']
    
    num_workers = conf['data']['num_workers']

    pin_memory = conf['data']['pin_memory']

    single_channel = conf['data']['single_channel']

    num_classes = conf['data']['num_classes']

    num_train_crops = conf['data']['num_train_crops']

    num_val_crops = conf['data']['num_val_crops']

    train_start_idx = conf['data']['train_start_idx']

    train_end_idx = conf['data']['train_end_idx']

    val_start_idx = conf['data']['val_start_idx']

    val_end_idx = conf['data']['val_end_idx']

    batch_size = conf['data']['batch_size']

    train_stride = conf['data']['train_stride']

    val_stride = conf['data']['val_stride']

    # Create inference directory
    if world_rank == 0:
        os.makedirs(inference_path, exist_ok=True)

    if single_channel:
        max_channels = 1
    else:
        max_channels = num_channels_used
        
        for i,k in enumerate(num_channels_used):
            if num_channels_used[k] > 1:
                max_channels = num_channels_used[k]
    
    # Model
    model = UNETR(
        in_channels=max_channels,
        out_channels=num_classes,
        img_size=tile_size,  # used for position embedding init; training crops match this
        feature_size=feature_size,
        hidden_size=embed_dim,
        mlp_dim=mlp_ratio * embed_dim,
        num_heads=num_heads,
        norm_name="instance",
        res_block=True,
        dropout_rate=drop_rate,
    ).to(device)   
    
    if dist.get_world_size() > 1:
        model = DDP(model,device_ids=[0],output_device=[0],find_unused_parameters=True)
    # Load checkpoint
    dist.barrier()
    map_location = 'cpu'    
    checkpoint = torch.load(os.path.join(checkpoint_path, checkpoint_filename + ".ckpt"), map_location=map_location)
    model.load_state_dict(checkpoint['model_state_dict']) 
    
    
    dist.barrier()
    model.eval()

    # Data
    data_module = NativePytorchDataModule(dict_root_dirs=dict_root_dirs,
        dict_start_idx=dict_start_idx,
        dict_end_idx=dict_end_idx,
        dict_buffer_sizes=dict_buffer_sizes,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        data_par_size = dist.get_world_size(),
        num_channels_available = num_channels_available,
        num_channels_used = num_channels_used,
        tile_size = tile_size,
        twoD = twoD,
        single_channel = single_channel,
        num_train_crops = num_train_crops,
        num_val_crops = num_val_crops,
        train_start_idx = train_start_idx,
        train_end_idx = train_end_idx,
        val_start_idx = val_start_idx,
        val_end_idx = val_end_idx,
        train_stride = train_stride,
        val_stride = val_stride,
    ).to(device)
    data_module.setup()
    val_dataloader = data_module.val_dataloader()

    # Loss and metrics
    '''
    if loss_fn == "focal":
        criterion = FocalLoss(reduction='mean', num_classes=num_classes)
    else:
        criterion = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-6)
    '''
    criterion = nn.CrossEntropyLoss()
    post_label = AsDiscrete(to_onehot=num_classes)
    post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
    dice_acc = DiceMetric(include_background=False, reduction=MetricReduction.NONE, get_not_nans=True)

    # CSV for logging
    if world_rank == 0:
        csv_file_path = os.path.join(inference_path, "inference_log.csv")
        print(f"Creating inference log at: {csv_file_path}")
        with open(csv_file_path, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['batch_idx', 'avg_loss', 'avg_acc', 'avg_inference_time', 'acc_c1', 'acc_c2', 'acc_c3', 'acc_c4'])

    total_loss = 0.0
    total_mean_acc = 0.0
    total_acc_per_class = None
    total_time = 0.0
    batch_count = 0
    all_preds = []
    all_labels = []
    
    
    for batch_idx, batch in enumerate(val_dataloader):
        start_time = time.time()
        data, label, coords = batch
        data = data.to(device)
        label = label.to(device)

        loss, output = training_step(data, label, model, patch_size, twoD, criterion)
        inference_time = time.time() - start_time
        '''
        # Compute accuracy
        labels_list = decollate_batch(label)
        labels_convert = [post_label(label_tensor) for label_tensor in labels_list]
        outputs_list = decollate_batch(output)
        output_convert = [post_pred(pred_tensor) for pred_tensor in outputs_list]
        acc = dice_acc(y_pred=output_convert, y=labels_convert)
        mean_acc = acc.mean()
        '''
        # Reduce across ranks for per-batch averages
        loss_tensor = torch.tensor(loss.item()).to(device)
        #acc_tensor = torch.tensor(mean_acc.item()).to(device)
        time_tensor = torch.tensor(inference_time).to(device)
        #acc_per_class = [torch.tensor(acc[i].item()).to(device) for i in range(len(acc))]
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        #dist.all_reduce(acc_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(time_tensor, op=dist.ReduceOp.SUM)
        #for a in acc_per_class:
        #    dist.all_reduce(a, op=dist.ReduceOp.SUM)
        if world_rank == 0:
            avg_loss_batch = loss_tensor.item() / world_size
            avg_acc_batch = 0 #acc_tensor.item() / world_size
            avg_time_batch = time_tensor.item() / world_size
            #avg_acc_per_class = [a.item() / world_size for a in acc_per_class]
            with open(csv_file_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                #writer.writerow([batch_idx, avg_loss_batch, avg_acc_batch, avg_time_batch] + avg_acc_per_class)
                writer.writerow([batch_idx, avg_loss_batch, avg_acc_batch, avg_time_batch])

        total_loss += loss.item()
        '''
        total_mean_acc += mean_acc.item()
        if total_acc_per_class is None:
            total_acc_per_class = [0.0] * len(acc)
        for i in range(len(acc)):
            total_acc_per_class[i] += acc[i].item()
        '''
        total_time += inference_time
        batch_count += 1

        # Collect for reconstruction
        for i in range(data.shape[0]):
            pred_logits = output[i].cpu().numpy()  # (C, D, H, W)
            label_np = label[i].cpu().numpy()
            coords_i = tuple(coords[i].squeeze().cpu().numpy())
            all_preds.append((pred_logits, coords_i))
            all_labels.append((label_np, coords_i))

        if world_rank == 0:
            #print(f"Rank {world_rank}, Batch {batch_idx}: loss {loss.item():.4f}, acc {mean_acc.item():.4f}, time {inference_time:.4f}s", flush=True)
            print(f"Rank {world_rank}, Batch {batch_idx}: loss {loss.item():.4f}, time {inference_time:.4f}s", flush=True)

    # Reconstruct full volume
    # Save preds and labels to files instead of gathering in memory
    preds_file = os.path.join(inference_path, f"preds_rank_{world_rank}.pkl")
    labels_file = os.path.join(inference_path, f"labels_rank_{world_rank}.pkl")
    with open(preds_file, 'wb') as f:
        pickle.dump(all_preds, f)
    with open(labels_file, 'wb') as f:
        pickle.dump(all_labels, f)
    
    dist.barrier()  # Wait for all ranks to save
    
    if world_rank == 0:
        # Load all preds and labels from files
        all_preds_flat = []
        all_labels_flat = []
        for rank in range(dist.get_world_size()):
            preds_file = os.path.join(inference_path, f"preds_rank_{rank}.pkl")
            labels_file = os.path.join(inference_path, f"labels_rank_{rank}.pkl")
            with open(preds_file, 'rb') as f:
                all_preds_flat.extend(pickle.load(f))
            with open(labels_file, 'rb') as f:
                all_labels_flat.extend(pickle.load(f))
        
        # Clean up files
        for rank in range(dist.get_world_size()):
            os.remove(os.path.join(inference_path, f"preds_rank_{rank}.pkl"))
            os.remove(os.path.join(inference_path, f"labels_rank_{rank}.pkl"))

        if all_preds_flat:
            # Assume all from same volume, get shape from first
            sample_pred, sample_coords = all_preds_flat[0]
            num_classes, tile_d, tile_h, tile_w = sample_pred.shape
            # Find max coords to determine volume size
            max_d = max(c[0] + tile_d for _, c in all_preds_flat)
            max_h = max(c[1] + tile_h for _, c in all_preds_flat)
            max_w = max(c[2] + tile_w for _, c in all_preds_flat)
            
            full_logits = np.full((max_d, max_h, max_w, num_classes), -np.inf, dtype=np.float32)
            full_label = np.zeros((max_d, max_h, max_w), dtype=np.uint8)
            print(f"Reconstructing full volume of size: {full_logits.shape}, {full_label.shape}")
            for pred_logits, coords in all_preds_flat:
                d, h, w = coords
                # pred_logits is (C, D, H, W), transpose to (D, H, W, C)
                pred_trans = np.transpose(pred_logits, (1, 2, 3, 0))
                full_logits[d:d+tile_d, h:h+tile_h, w:w+tile_w] = np.maximum(
                    full_logits[d:d+tile_d, h:h+tile_h, w:w+tile_w], pred_trans
                )
            
            # Argmax over classes
            full_pred = full_logits.argmax(axis=-1).astype(np.uint8)
            
            for label, coords in all_labels_flat:
                d, h, w = coords
                full_label[d:d+tile_d, h:h+tile_h, w:w+tile_w] = label
            
            # Save full volumes
            tifffile.imwrite(os.path.join(inference_path, "full_pred_volume.tiff"), full_pred)
            tifffile.imwrite(os.path.join(inference_path, "full_label_volume.tiff"), full_label)
            print("Saved full reconstructed volumes.")

    # Overall stats
    total_loss_tensor = torch.tensor(total_loss).to(device)
    total_mean_acc_tensor = torch.tensor(total_mean_acc).to(device)
    #total_acc_per_class_tensors = [torch.tensor(total_acc_per_class[i]).to(device) for i in range(len(total_acc_per_class))]
    total_time_tensor = torch.tensor(total_time).to(device)
    batch_count_tensor = torch.tensor(batch_count).to(device)
    dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_mean_acc_tensor, op=dist.ReduceOp.SUM)
    #for t in total_acc_per_class_tensors:
    #    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    dist.all_reduce(total_time_tensor, op=dist.ReduceOp.SUM)
    dist.all_reduce(batch_count_tensor, op=dist.ReduceOp.SUM)
    if world_rank == 0:
        total_batches = batch_count_tensor.item()
        avg_loss = total_loss_tensor.item() / total_batches
        avg_acc = total_mean_acc_tensor.item() / total_batches
        #avg_acc_per_class = [t.item() / total_batches for t in total_acc_per_class_tensors]
        avg_time = total_time_tensor.item() / total_batches
        print(f"Overall: avg_loss {avg_loss:.4f}, avg_acc {avg_acc:.4f}, avg_time {avg_time:.4f}s", flush=True)
        with open(csv_file_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['overall', avg_loss, avg_acc, avg_time])

if __name__ == "__main__":
    os.environ['MASTER_ADDR'] = str(os.environ['HOSTNAME'])
    os.environ['MASTER_PORT'] = "29500"
    os.environ['WORLD_SIZE'] = os.environ['SLURM_NTASKS']
    os.environ['RANK'] = os.environ['SLURM_PROCID']

    world_size = int(os.environ['SLURM_NTASKS'])
    world_rank = int(os.environ['SLURM_PROCID'])
    local_rank = int(os.environ['SLURM_LOCALID'])

    torch.cuda.set_device(0)
    device = torch.device('cuda:0')

    dist.init_process_group('nccl', timeout=timedelta(seconds=7200000), rank=world_rank, world_size=world_size, device_id=torch.device('cuda:0'))

    print(f"Using dist.init_process_group. world_size {world_size}, rank {world_rank}", flush=True)
    
    main(device, world_rank, local_rank)

    dist.destroy_process_group()