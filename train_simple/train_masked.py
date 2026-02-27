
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
from src.arch import MAE
import functools

import torch.profiler
from torch.profiler import profile, record_function, ProfilerActivity

import time

from src.dataloaders.base.datamodule import NativePytorchDataModule
from src.utils.metrics import masked_mse


def patchify( data, patch_size, twoD):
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

def training_step(data, net: MAE, patch_size, twoD, loss_fn, batch_idx, inference_path, epoch, max_epochs):
    output, mask = net.forward(data)
    target = net.patchify(data, patch_size)
    if loss_fn == "maskMSE":
        #output, mask = net.forward(data)
        criterion = masked_mse
        #target = patchify(data, patch_size, twoD)
        loss = criterion(output,target,mask)
    elif loss_fn == "l1":
        criterion = nn.L1Loss()
        loss = criterion(output, target)
    else: #Default use full MSE
        #output, _ = net.forward(data)
        criterion = nn.MSELoss()
        #target = patchify(data, patch_size, twoD)
        loss = criterion(output,target)
    
    
    if epoch == max_epochs-1:
    #if batch_idx == 0:
        pred_unpatched = net.unpatchify(output, data, patch_size)
        pred_unpatched = torch.clip(pred_unpatched, min=0.0, max=1.0)

        num_channels = data.shape[1]
        
        #Save a single item of batch for visualization
        for i in range(num_channels):
            if twoD:
                save_image(data[0,i,:,:], inference_path+'/gt_epoch'+str(epoch)+'_batch'+str(batch_idx)+'.png')
                save_image(pred_unpatched[0,i,:,:], inference_path+'/pred_epoch'+str(epoch)+'_batch'+str(batch_idx)+'.png')

            else:
                #Save a middle slice for 3D visualization
                save_image(data[0,i,:,int(patch_size/2),:], inference_path+'/gt_epoch'+str(epoch)+'_batch'+str(batch_idx)+'.png')
                save_image(pred_unpatched[0,i,:,int(patch_size/2),:], inference_path+'/pred_epoch'+str(epoch)+'_batch'+str(batch_idx)+'.png')
        
    
    return loss


def main(device):
#1. Load arguments from config file and setup parallelization
##############################################################################################################

    print("in main()","sys.argv[1] ",sys.argv[1],flush=True) 
    world_size = int(os.environ['SLURM_NTASKS'])
    world_rank = dist.get_rank()


# Load config file for experiment
#    try:
    config_path = sys.argv[1]

    if world_rank==0:
        print("config_path ",config_path,flush=True)

    conf = yaml.load(open(config_path,'r'), Loader=yaml.FullLoader)

    if world_rank==0: 
        print(conf,flush=True)

    #seed = conf['seed_everything']

    max_epochs= conf['trainer']['max_epochs']

    checkpoint_path = conf['trainer']['checkpoint_path']
  
    checkpoint_filename = conf['trainer']['checkpoint_filename']

    inference_path = conf['trainer']['inference_path']

    resume_from_checkpoint = conf['trainer']['resume_from_checkpoint']
 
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
    decoder_embed_dim = conf['model']['net']['init_args']['decoder_embed_dim']

    decoder_depth = conf['model']['net']['init_args']['decoder_depth']

    decoder_num_heads = conf['model']['net']['init_args']['decoder_num_heads']
############

    mlp_ratio = conf['model']['net']['init_args']['mlp_ratio']

    mlp_ratio_decoder = conf['model']['net']['init_args']['mlp_ratio_decoder']

    drop_path = conf['model']['net']['init_args']['drop_path']

    drop_rate = conf['model']['net']['init_args']['drop_rate']

    mask_ratio = conf['model']['net']['init_args']['mask_ratio']

    linear_decoder = conf['model']['net']['init_args']['linear_decoder']

    twoD = conf['model']['net']['init_args']['twoD']

    dict_root_dirs = conf['data']['dict_root_dirs']

    dict_start_idx = conf['data']['dict_start_idx']

    dict_end_idx = conf['data']['dict_end_idx']

    dict_buffer_sizes = conf['data']['dict_buffer_sizes']

    num_channels_available = conf['data']['num_channels_available']

    num_channels_used = conf['data']['num_channels_used']

    batch_size = conf['data']['batch_size']

    num_workers = conf['data']['num_workers']

    pin_memory = conf['data']['pin_memory']

    tile_size_x = tile_size[0]
    tile_size_y = tile_size[1]
    tile_size_z = tile_size[2]
    if world_rank==0:
        print("lr ",lr,"beta_1 ",beta_1,"beta_2",beta_2,"weight_decay",weight_decay,flush=True)

        print("tile_size",tile_size,"tile_size_x",tile_size_x,"tile_size_y",tile_size_y,"patch_size",patch_size,"emb_dim",emb_dim,"depth",depth,"decoder_depth",decoder_depth,"num_heads",num_heads,"mlp_ratio",mlp_ratio,"drop_path",drop_path,"drop_rate",drop_rate,flush=True)
        print("dict_root_dirs",dict_root_dirs,"batch_size",batch_size,"num_workers",num_workers,flush=True)
        print("warmup_steps",warmup_steps,"max_steps",max_steps,"warmup_start_lr",warmup_start_lr,"eta_min",eta_min,flush=True)
        print("checkpoint_path",checkpoint_path,"checkpoint_filename",checkpoint_filename,"resume_from_checkpoint",resume_from_checkpoint, flush=True)

    assert (tile_size_x%patch_size)==0, "tile_size_x % patch_size must be 0"
    assert (tile_size_y%patch_size)==0, "tile_size_y % patch_size must be 0"

#2. Initialize model, optimizer, and scheduler
##############################################################################################################
    model = MAE(
        img_size=tile_size,
        patch_size=patch_size,
        in_chans=num_channels_used,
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

    ).to(device)

    local_rank = int(os.environ['SLURM_LOCALID'])
    model = DDP(model,device_ids=[local_rank],output_device=[local_rank])
 
    optimizer = configure_optimizer(model,lr,beta_1,beta_2,weight_decay)

    if not resume_from_checkpoint:
        epoch_start = 0
        isExist = os.path.exists(checkpoint_path)
        if not isExist:
            # Create a new directory because it does not exist
            os.makedirs(checkpoint_path,exist_ok=True)
            print("The new checkpoint directory is created!")        
    else:
        dist.barrier()
        #map_location = 'cuda:'+str(device)
        map_location = 'cpu'
        checkpoint = torch.load(checkpoint_path+"/"+checkpoint_filename+".ckpt",map_location=map_location)
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch_start = checkpoint['epoch']
        epoch_start += 1
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        del checkpoint


    dist.barrier()


    scheduler = configure_scheduler(optimizer,warmup_steps,max_steps,warmup_start_lr,eta_min)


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
        tile_size_x = tile_size_x,
        tile_size_y = tile_size_y,
        tile_size_z = tile_size_z,
        twoD = twoD
    ).to(device)

    data_module.setup()

    train_dataloader = data_module.train_dataloader()

    nbatches = 0
    for _ in train_dataloader:
        nbatches = nbatches +1

    print("rank",world_rank,"nbatches",nbatches,flush=True)

    #nbatches is never the same across each train_dataloader due to cropping of datasets. Therefore we gather all nbatches and take the minimum and use that for length of train_dataloader so that each GPU has the same number of batches

    nbatches_list = [torch.zeros(1, dtype=torch.int64, device=device) for _ in range(dist.get_world_size())]
    nbatches_tensor = torch.tensor(nbatches, dtype=torch.int64, device=device)
    dist.all_gather(nbatches_list, nbatches_tensor)
    nbatches_min = min(nbatches_list)
    print("rank",world_rank,"nbatches_min",nbatches_min,flush=True)

#4. Training Loop
##############################################################################################################
    isExist = os.path.exists(inference_path)
    if not isExist:
        # Create a new directory because it does not exist
        os.makedirs(inference_path,exist_ok=True)
        print("The new inference directory is created!")        

    for epoch in range(epoch_start,max_epochs):
        #tell the model that we are in train mode. Matters because we have the dropout
        model.train()
        loss = 0.0
        epoch_loss = torch.tensor(0.0 , dtype=torch.float32, device=device)
        if world_rank==0:
            print("epoch ",epoch,flush=True)
        
        counter = 0
        for batch_idx, batch in enumerate(train_dataloader):
            counter = counter + 1
            if counter > nbatches_min:
                print("A GPU ran out of data, moving to next epoch", flush=True)
                break
            
            data = batch.to(device)

            loss = training_step(data, model, patch_size, twoD, loss_fn, batch_idx, inference_path, epoch, max_epochs)
            loss.detach()
            #Gather losses from all DDP ranks
            lossy = distributed_all_gather([loss], out_numpy=True)
            #Calculate Average Loss
            it_loss = np.mean(np.mean(np.stack(lossy,axis=0),axis=0),axis=0)

            epoch_loss += it_loss
    
            if world_rank==0:
                print("epoch: ",epoch,"batch_idx",batch_idx,"world_rank",world_rank,"it_loss ",it_loss,flush=True)
    
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()


        if world_rank==0:
            #print("epoch: ",epoch," epoch_loss ",epoch_loss, " epoch_val_loss ",epoch_val_loss, flush=True)
            print("epoch: ",epoch," epoch_loss ",epoch_loss, flush=True)

        if world_rank ==0:    
            # Check whether the specified checkpointing path exists or not
            isExist = os.path.exists(checkpoint_path)
            if not isExist:
                # Create a new directory because it does not exist
                os.makedirs(checkpoint_path,exist_ok=True)
                print("The new checkpoint directory is created!")        


        model_states = model.state_dict()
        optimizer_states = optimizer.state_dict()


        if world_rank == 0:
     
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_states,
                'optimizer_state_dict': optimizer_states,
                }, checkpoint_path+"/"+checkpoint_filename+".ckpt")
     
        dist.barrier()
        del model_states
        del optimizer_states
    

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

    dist.init_process_group('nccl', timeout=timedelta(seconds=7200000), rank=world_rank, world_size=world_size)

#    initialize_process()

    print("Using dist.init_process_group. world_size ",world_size,flush=True)
    
    main(device)

    dist.destroy_process_group()
