
# coding: utf-8

# # Sequence Parallel Visual Transformer
# 
# Training Visual Transformer on *Dogs vs Cats Data*
# 
# * Dogs vs. Cats Redux: Kernels Edition - https://www.kaggle.com/c/dogs-vs-cats-redux-kernels-edition
# * Base Code - https://www.kaggle.com/reukki/pytorch-cnn-tutorial-with-cats-and-dogs/


import glob
import os
import sys
import random
from datetime import timedelta
import zipfile

import argparse
import numpy as np
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.cuda.amp
from torch.amp import autocast, GradScaler
#from PIL import Image

import subprocess
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

import pathlib
from einops import rearrange, repeat, reduce
#from scipy.io import loadmat
from torchvision.utils import save_image
import copy

import time
from functools import partial
#import imageio

#from batchgenerators.utilities.file_and_folder_operations import *
from collections import OrderedDict

from src.utils.utils import distributed_all_gather
from src.utils.lr_scheduler import LinearWarmupCosineAnnealingLR

import yaml
import csv
from src.arch import MAE
from src.arch import UNETR
import functools
from functools import partial

import torch.profiler
from torch.profiler import profile, record_function, ProfilerActivity

import time
from monai.losses import DiceCELoss, DiceLoss
from monai.data import decollate_batch
from monai.transforms import Activations, AsDiscrete, Compose
from monai.metrics import DiceMetric, GeneralizedDiceScore
from monai.utils.enums import MetricReduction
from monai.inferers import sliding_window_inference

#from src.datamodule import NativePytorchDataModule, NativePytorchDataModuleTest 
from src.dataloaders.crystal.datamodule import NativePytorchDataModule
#from src.utils.metrics import masked_mse
from src.utils.metrics import FocalLoss
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cuda.cufft_plan_cache.max_size = 0
 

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

def configure_optimizer(model,lr,beta_1,beta_2,weight_decay):
    decay = []
    no_decay = []
    for name, m in model.named_parameters():
        if "var_embed" in name or "pos_embed" in name or "time_pos_embed" in name:
            no_decay.append(m)
        else:
            decay.append(m)

    optimizer = torch.optim.AdamW(
        [
        {
            "params": decay,
            "lr": lr,
            "betas": (beta_1, beta_2),
            "weight_decay": weight_decay,
        },
        {
            "params": no_decay,
            "lr": lr,
            "betas": (beta_1, beta_2),
            "weight_decay": 0,
        },
        ]
    )

    return optimizer



def configure_scheduler(optimizer,warmup_steps,max_steps,warmup_start_lr,eta_min):
    
    lr_scheduler = LinearWarmupCosineAnnealingLR(
        optimizer,
        warmup_steps,
        max_steps,
        warmup_start_lr,
        eta_min,
    )

    return lr_scheduler

def training_step(data, label, net: UNETR, patch_size, twoD, criterion):
    #print('data, label:', data.size(), label.size())
    #patch_data = patchify(data, patch_size, twoD)
    #print('patchify data:', patch_data.shape)
    output = net.forward(data)
    #print('output:',output.size(), label.size())
    label = label.squeeze(1)  # Squeeze the channel dimension if present
    label = label.long()  # Convert to long for cross_entropy
    loss = criterion(output,label)
    #target = patchify(data, patch_size, twoD)
    #Default use full MSE
    #output, _ = net.forward(data)
    #criterion = nn.MSELoss()
    #target = patchify(data, patch_size, twoD)
    
    '''
    if epoch == max_epochs-1:
    #if batch_idx == 0:
        pred_unpatched = unpatchify(output, data, patch_size, twoD)
        pred_unpatched = torch.clip(pred_unpatched, min=0.0, max=1.0)

        num_channels = data.shape[1]
        
    '''
    return loss, output


def main(device):
    #1. Load arguments from config file and setup parallelization
    ##############################################################################################################

    parser = argparse.ArgumentParser(description='Train Crystal UNETR')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--train_start_idx', type=int, help='Override train_start_idx')
    parser.add_argument('--train_end_idx', type=int, help='Override train_end_idx')
    #parser.add_argument('--val_start_idx', type=int, help='Override val_start_idx')
    #parser.add_argument('--val_end_idx', type=int, help='Override val_end_idx')
    
    args = parser.parse_args()

    print("in main()","config ",args.config,flush=True) 
    world_size = int(os.environ['SLURM_NTASKS'])
    world_rank = dist.get_rank()


    # Load config file for experiment
    config_path = args.config

    if world_rank==0:
        print("config_path ",config_path,flush=True)

    conf = yaml.load(open(config_path,'r'), Loader=yaml.FullLoader)
    
    # Override config with command line args if provided
    if args.train_start_idx is not None:
        conf['data']['train_start_idx'] = args.train_start_idx
    if args.train_end_idx is not None:
        conf['data']['train_end_idx'] = args.train_end_idx
    #if args.val_start_idx is not None:
    #    conf['data']['val_start_idx'] = args.val_start_idx
    #if args.val_end_idx is not None:
    #    conf['data']['val_end_idx'] = args.val_end_idx

    if world_rank==0: 
        print(conf,flush=True)

    #seed = conf['seed_everything']

    max_epochs= conf['trainer']['max_epochs']

    checkpoint_path = conf['trainer']['checkpoint_path']
  
    checkpoint_filename = conf['trainer']['checkpoint_filename']
    
    checkpoint_filename_for_loading = conf['trainer']['checkpoint_filename_for_loading']

    inference_path = conf['trainer']['inference_path']

    resume_from_checkpoint = conf['trainer']['resume_from_checkpoint']
    use_pretrained_mae_model = conf['trainer']['use_pretrained_mae_model']
    freeze_encoder = conf['trainer'].get('freeze_encoder', False)

    mae_checkpoint_path = conf['trainer']['mae_checkpoint_path']

    mae_checkpoint_filename = conf['trainer']['mae_checkpoint_filename']
 

    lr = float(conf['model']['lr'])

    beta_1 = float(conf['model']['beta_1'])

    beta_2 = float(conf['model']['beta_2'])

    weight_decay = float(conf['model']['weight_decay'])

    warmup_steps =  conf['model']['warmup_steps']

    max_steps =  conf['model']['max_steps']

    warmup_start_lr =  float(conf['model']['warmup_start_lr'])

    eta_min =  float(conf['model']['eta_min'])

    loss_fn =  conf['model']['loss_fn']

    tile_size =  conf['model']['net']['init_args']['tile_size']

    patch_size =  conf['model']['net']['init_args']['patch_size']
 
    emb_dim =  conf['model']['net']['init_args']['embed_dim']

    depth =  conf['model']['net']['init_args']['depth']

    num_heads = conf['model']['net']['init_args']['num_heads']

    ############
    '''
    decoder_embed_dim = conf['model']['net']['init_args']['decoder_embed_dim']

    decoder_depth = conf['model']['net']['init_args']['decoder_depth']

    decoder_num_heads = conf['model']['net']['init_args']['decoder_num_heads']
    '''
    ############

    mlp_ratio = conf['model']['net']['init_args']['mlp_ratio']

    mlp_ratio_decoder = conf['model']['net']['init_args']['mlp_ratio_decoder']

    drop_path = conf['model']['net']['init_args']['drop_path']

    drop_rate = conf['model']['net']['init_args']['drop_rate']

    linear_decoder = conf['model']['net']['init_args']['linear_decoder']

    twoD = conf['model']['net']['init_args']['twoD']
    linear_decoder = conf['model']['net']['init_args']['linear_decoder']

    use_varemb = conf['model']['net']['init_args']['use_varemb']

    feature_size = conf['model']['net']['init_args']['feature_size']

    skip_connection = conf['model']['net']['init_args']['skip_connection']

    dict_root_dirs = conf['data']['dict_root_dirs']

    dict_start_idx = conf['data']['dict_start_idx']

    dict_end_idx = conf['data']['dict_end_idx']

    dict_buffer_sizes = conf['data']['dict_buffer_sizes']

    num_channels_available = conf['data']['num_channels_available']

    num_channels_used = conf['data']['num_channels_used']

    batch_size = conf['data']['batch_size']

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

    train_stride = conf['data']['train_stride']

    val_stride = conf['data']['val_stride']

    #These configs need only for finetuning with pre-trained MAE model
    decoder_embed_dim = conf['model']['net']['init_args']['decoder_embed_dim']

    decoder_depth = conf['model']['net']['init_args']['decoder_depth']

    decoder_num_heads = conf['model']['net']['init_args']['decoder_num_heads']

    mlp_ratio_decoder = conf['model']['net']['init_args']['mlp_ratio_decoder']

    mask_ratio = conf['model']['net']['init_args']['mask_ratio']
    
    inference_path = conf['trainer']['inference_path']

    tile_size_x = tile_size[0]
    tile_size_y = tile_size[1]
    tile_size_z = tile_size[2]
    assert (tile_size_x%patch_size)==0, "tile_size_x % patch_size must be 0"
    assert (tile_size_y%patch_size)==0, "tile_size_y % patch_size must be 0"
    assert (tile_size_z%patch_size)==0, "tile_z % patch_size must be 0"

#2. Initialize model, optimizer, and scheduler
##############################################################################################################
    
    if single_channel:
        max_channels = 1
    else:
        max_channels = num_channels_used
        
        for i,k in enumerate(num_channels_used):
            if num_channels_used[k] > 1:
                max_channels = num_channels_used[k]
        
    
    model = UNETR(
        img_size=tile_size,
        patch_size=patch_size,
        in_chans=max_channels,
        num_classes=num_classes,
        embed_dim=emb_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        drop_path_rate=drop_path,
        drop_rate=drop_rate,
        linear_decoder=linear_decoder,
        twoD=twoD,
        global_pool='no_reduce',
        class_token=False,
        weight_init='skip',
        feature_size=feature_size,
        skip_connection=skip_connection,
        #default_vars=default_vars,
        single_channel=single_channel,
        use_varemb=use_varemb
    ).to(device)
    
    #local_rank = int(os.environ['SLURM_LOCALID'])
    #model = DDP(model,device_ids=[local_rank],output_device=[local_rank])
    model = DDP(model,device_ids=[local_rank],output_device=[local_rank],find_unused_parameters=True)
    model.module.grad_checkpointing = True
    optimizer = configure_optimizer(model,lr,beta_1,beta_2,weight_decay)
    scheduler = configure_scheduler(optimizer,warmup_steps,max_steps,warmup_start_lr,eta_min)
    scaler = GradScaler('cuda')
    criterion = FocalLoss(reduction='mean', num_classes=num_classes) 
    #criterion = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-6)
    if not resume_from_checkpoint:
        epoch_start = 0
        isExist = os.path.exists(checkpoint_path)
        if not isExist:
            # Create a new directory because it does not exist
            os.makedirs(checkpoint_path,exist_ok=True)
            print("The new checkpoint directory is created!")  
        loss_list = []

        if use_pretrained_mae_model:
            #state_dict = []
            if single_channel:
                max_channels = 1
            else:
                #max_channels = num_channels_used
                for i,k in enumerate(num_channels_used):
                    if num_channels_used[k] > 1:
                        max_channels = num_channels_used[k]
                
            mae_model = MAE(
                img_size=tile_size,
                patch_size=patch_size,
                in_chans=max_channels,
                embed_dim=emb_dim,
                depth=depth,
                num_heads=num_heads,
                decoder_depth=decoder_depth,
                decoder_embed_dim=decoder_embed_dim, 
                decoder_num_heads=decoder_num_heads,
                mlp_ratio=mlp_ratio,
                drop_path_rate=drop_path,
                drop_rate=drop_rate,
                mask_ratio=mask_ratio,
                linear_decoder=linear_decoder,
                twoD=twoD,
                global_pool='no_reduce',
                class_token=False,
                mlp_ratio_decoder=mlp_ratio_decoder,
                weight_init='skip',
                #single_channel=single_channel,
                #aggregated_variables=aggregated_variables,
                #use_varemb=use_varemb
            ).to(device)
            #mae_model = DDP(mae_model,device_ids=[local_rank],output_device=[local_rank])
            #find_unused_parameters=True is needed when single_channel=True since var_embed for each channel not always used
            mae_model = DDP(mae_model,device_ids=[local_rank],output_device=[local_rank],find_unused_parameters=True)
            mae_model.module.grad_checkpointing = True
            dist.barrier()

            map_location = 'cpu'
            mae_checkpoint = torch.load(mae_checkpoint_path+"/"+mae_checkpoint_filename+".ckpt", weights_only=True, map_location=map_location)
            mae_model.load_state_dict(mae_checkpoint['model_state_dict'])

            new_state_dict = OrderedDict()
            encoder_dict = new_state_dict
            model_dict = mae_model.state_dict()
            #decoder_dict = {k: v for k, v in model_dict.items() if ('decoder_pred' in k or 'attn_layers_decoder' in k or 'mask_token' in k)}
            encoder_dict = {k: v for k,v in model_dict.items() if ('decoder' not in k and 'mask_token' not in k)}
            #state_dict.append(encoder_dict)

            model_dict = model.state_dict()
            model_dict.update(encoder_dict)
            model.load_state_dict(model_dict)
            #for name, param in model_dict.items():
            #    print(f"Layer: {name} | Shape: {param.shape}")
            del mae_checkpoint
            del mae_model
            del encoder_dict
      
    else:
        dist.barrier()
        #map_location = 'cuda:'+str(device)
        map_location = 'cpu'
        checkpoint = torch.load(checkpoint_path+"/"+checkpoint_filename_for_loading+".ckpt",map_location=map_location)
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch_start = checkpoint['epoch']
        epoch_start += 1
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        loss_list = checkpoint['loss_list']
        del checkpoint


    dist.barrier()
    if world_rank==0:
        print("pretrained model loaded!!", epoch_start)
        
    # Freeze encoder if specified
    if freeze_encoder:
        if world_rank == 0:
            print("Freezing encoder layers...")
        decoder_keywords = ['encoder', 'decoder', 'out', 'proj_feat', 'mlp_head', 'upsample']
        for name, param in model.named_parameters():
            if any(keyword in name for keyword in decoder_keywords):
                # These are decoder parts, keep them trainable
                param.requires_grad = True
            else:
                # These are encoder parts (patch_embed, pos_embed, blocks, etc.)
                param.requires_grad = False
        if world_rank == 0:
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.2f}%)")

    #3. Initialize Dataloader
    ##############################################################################################################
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

    train_dataloader = data_module.train_dataloader()
    #commenting validation dataloader for faster training
    #val_dataloader = data_module.val_dataloader()
    
    nbatches = len(train_dataloader)
    
    #print("rank",world_rank,"nbatches",nbatches,flush=True)
    
    #nbatches is never the same across each train_dataloader due to cropping of datasets. Therefore we gather all nbatches and take the minimum and use that for length of train_dataloader so that each GPU has the same number of batches
    
    nbatches_list = [torch.zeros(1, dtype=torch.int64, device=device) for _ in range(dist.get_world_size())]
    nbatches_tensor = torch.tensor(nbatches, dtype=torch.int64, device=device)
    dist.all_gather(nbatches_list, nbatches_tensor)
    nbatches_min = min(nbatches_list)
    
    
    
#4. Training Loop
##############################################################################################################
    isExist = os.path.exists(inference_path)
    if not isExist:
        # Create a new directory because it does not exist
        os.makedirs(inference_path,exist_ok=True)
        print("The new inference directory is created!")        
    
    #dice_acc = DiceMetric(include_background=False, reduction=MetricReduction.MEAN, get_not_nans=True)

    if world_rank == 0:
        csv_file_path = os.path.join(checkpoint_path, f"{checkpoint_filename}_losses.csv")
        if not resume_from_checkpoint or not os.path.exists(csv_file_path):
            with open(csv_file_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow(['epoch', 'train_loss', 'val_loss', 'epoch_time', 'avg_fwd_time', 'avg_bwd_time', 'avg_data_time'])
    model.train()
    for epoch in range(epoch_start,max_epochs):
        fwd_times = []
        bwd_times = []
        data_times = []
        start_epoch_time = time.time()
        #tell the model that we are in train mode. Matters because we have the dropout
        model.train()
        loss = 0.0
        epoch_loss = 0
        
        counter = 0
        for batch_idx, batch in enumerate(train_dataloader):
            counter = counter + 1
            if counter > nbatches_min:
                print("A GPU ran out of data, moving to next epoch", flush=True)
                break
            start_data = time.time()
            data, label = batch[:2]
            data = data.to(device)
            label = label.to(device)
            data_time = time.time() - start_data
            data_times.append(data_time)
            
            start_fwd = time.time()
            with autocast('cuda'):
                loss, output = training_step(data, label, model, patch_size, twoD, criterion)
            fwd_time = time.time() - start_fwd
            fwd_times.append(fwd_time)
            #epoch_loss += loss.detach()
            
            loss.detach()
            #Gather losses from all DDP ranks
            lossy = distributed_all_gather([loss], out_numpy=True)
            #Calculate Average Loss
            it_loss = np.mean(np.mean(np.stack(lossy,axis=0),axis=0),axis=0)
            epoch_loss += it_loss
    
            if world_rank==0:
                print("epoch: ",epoch,"batch_idx",batch_idx,"world_rank",world_rank,"it_loss ",it_loss,flush=True)
    
            optimizer.zero_grad()
            start_bwd = time.time()
            scaler.scale(loss).backward()
            bwd_time = time.time() - start_bwd
            bwd_times.append(bwd_time)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        epoch_time = time.time() - start_epoch_time
        avg_fwd = sum(fwd_times) / len(fwd_times) if fwd_times else 0.0
        avg_bwd = sum(bwd_times) / len(bwd_times) if bwd_times else 0.0
        avg_data = sum(data_times) / len(data_times) if data_times else 0.0

        # Validation
        val_loss = 0.0
        '''
        #commenting validation for faster training
        model.eval()
        with torch.no_grad():
            for batch in val_dataloader:
                data, label = batch[:2]
                data = data.to(device)
                label = label.to(device)
                loss, _ = training_step(data, label, model, patch_size, twoD, criterion)
                loss.detach()
                lossy = distributed_all_gather([loss], out_numpy=True)
                it_loss = np.mean(np.mean(np.stack(lossy,axis=0),axis=0),axis=0)
                val_loss += it_loss
        model.train()
        '''
        if world_rank==0:
            #print("epoch: ",epoch," epoch_loss ",epoch_loss, " epoch_val_loss ",epoch_val_loss, flush=True)
            with open(csv_file_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerow([epoch, epoch_loss, val_loss, epoch_time, avg_fwd, avg_bwd, avg_data])
            print("epoch: ",epoch," epoch_loss ",epoch_loss, " val_loss ", val_loss, " epoch_time ", epoch_time, " avg_fwd ", avg_fwd, " avg_bwd ", avg_bwd, " avg_data ", avg_data, flush=True)

        if world_rank ==0:    
            # Check whether the specified checkpointing path exists or not
            isExist = os.path.exists(checkpoint_path)
            if not isExist:
                # Create a new directory because it does not exist
                os.makedirs(checkpoint_path,exist_ok=True)
                print("The new checkpoint directory is created!")        


        model_states = model.state_dict()
        optimizer_states = optimizer.state_dict()
        scheduler_states = scheduler.state_dict()
        if world_rank == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_states,
                'optimizer_state_dict': optimizer_states,
                'scheduler_state_dict': scheduler_states,
                'loss_list' : loss_list,
                }, checkpoint_path+"/"+checkpoint_filename+".ckpt")        
     
        dist.barrier()
        del model_states
        del optimizer_states
        del scheduler_states

if __name__ == "__main__":

    os.environ['MASTER_ADDR'] = str(os.environ['HOSTNAME'])
    os.environ['MASTER_PORT'] = "29500"
    os.environ['WORLD_SIZE'] = os.environ['SLURM_NTASKS']
    os.environ['RANK'] = os.environ['SLURM_PROCID']
    world_size = int(os.environ['SLURM_NTASKS'])
    world_rank = int(os.environ['SLURM_PROCID'])
    local_rank = int(os.environ['SLURM_LOCALID'])

    torch.cuda.set_device(local_rank)
    device = torch.cuda.current_device()



    #torch.backends.cudnn.benchmark = True

    dist.init_process_group('nccl', timeout=timedelta(seconds=7200000), rank=world_rank, world_size=world_size, device_id=torch.device(f'cuda:{local_rank}'))

#    initialize_process()

    #print("Using dist.init_process_group. world_size ",world_size,flush=True)
    
    main(device)

    dist.destroy_process_group()
