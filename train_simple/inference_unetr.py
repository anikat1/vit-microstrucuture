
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
from src.dataloaders.unetr.datamodule import NativePytorchDataModule
from src.utils.metrics import masked_mse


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


def inference_step(data, label, net: UNETR, patch_size, twoD, batch_idx, inference_path):
    output = net.forward(data)
    criterion = DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-6)
    loss = criterion(output,label)

    if world_rank==0:
        print("batch_idx:", batch_idx, data.size, output.size, label.size)
        #np_path = np.array(path)
        #np.save(inference_path+"batch"+str(batch_idx)+".npy")
        np.savez_compressed(inference_path+'/input_batch'+str(batch_idx)+".npz", image=data.detach().cpu().numpy())
        np.savez_compressed(inference_path+'/pred_batch'+str(batch_idx)+".npz", image=output.detach().cpu().numpy())
        np.savez_compressed(inference_path+'/gt_batch'+str(batch_idx)+".npz", image=label.detach().cpu().numpy())  

    return loss, output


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
    use_pretrained_mae_model = conf['trainer']['use_pretrained_mae_model']

    mae_checkpoint_path = conf['trainer']['mae_checkpoint_path']

    mae_checkpoint_filename = conf['trainer']['mae_checkpoint_filename']
 
    tile_size =  conf['model']['net']['init_args']['tile_size']

    patch_size =  conf['model']['net']['init_args']['patch_size']
 
    emb_dim =  conf['model']['net']['init_args']['embed_dim']

    depth =  conf['model']['net']['init_args']['depth']

    num_heads = conf['model']['net']['init_args']['num_heads']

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
    batch_start = conf['data']['batch_start']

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
            dist.barrier()

            map_location = 'cpu'
            mae_checkpoint = torch.load(mae_checkpoint_path+"/"+mae_checkpoint_filename+".ckpt",map_location=map_location)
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
            del mae_checkpoint
            del mae_model
            del encoder_dict
      
    else:
        dist.barrier()
        #map_location = 'cuda:'+str(device)
        map_location = 'cpu'
        checkpoint = torch.load(checkpoint_path+"/"+checkpoint_filename+".ckpt",map_location=map_location)
        model.load_state_dict(checkpoint['model_state_dict'])
        loss_list = checkpoint['loss_list']
        del checkpoint


    dist.barrier()
    if world_rank==0:
        print("pretrained model loaded!!")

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
        twoD = twoD,
        return_label = True,
        single_channel = single_channel,
    ).to(device)

    data_module.setup()

    train_dataloader = data_module.train_dataloader()
    '''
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
    '''
    #if world_rank==0:
    print("data loader done!!")
#4. Training Loop
##############################################################################################################
    isExist = os.path.exists(inference_path)
    if not isExist:
        # Create a new directory because it does not exist
        os.makedirs(inference_path,exist_ok=True)
        print("The new inference directory is created!")        
    
    post_label = AsDiscrete(to_onehot=num_classes)
    post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
    dice_acc = DiceMetric(include_background=False, reduction=MetricReduction.MEAN, get_not_nans=True)
    
    model.eval()
    loss = 0.0
    epoch_loss = 0
    
    #counter = 0
    for batch_idx, batch in enumerate(train_dataloader):
        #counter = counter + 1
        if batch_idx<batch_start:
            continue
        #if counter > nbatches_min:
        #    print("A GPU ran out of data, moving to next epoch", flush=True)
        #    break
        data, label = batch
        data = data.to(device)
        label = label.to(device)

        loss, output = inference_step(data, label, model, patch_size, twoD, batch_idx, inference_path)
        #epoch_loss += loss.detach()
        train_labels_list = decollate_batch(label)
        train_labels_convert = [post_label(train_label_tensor) for train_label_tensor in train_labels_list]
        train_outputs_list = decollate_batch(output)
        train_output_convert = [post_pred(train_pred_tensor) for train_pred_tensor in train_outputs_list]
        acc = dice_acc(y_pred=train_output_convert, y=train_labels_convert)

        loss.detach()
        #Gather losses from all DDP ranks
        lossy = distributed_all_gather([loss], out_numpy=True)
        #Calculate Average Loss
        it_loss = np.mean(np.mean(np.stack(lossy,axis=0),axis=0),axis=0)
        epoch_loss += it_loss

        if world_rank==0:
            print("batch_idx",batch_idx,"world_rank",world_rank,"it_loss ",it_loss,"dice ",acc,flush=True)


    if world_rank==0:
        #print("epoch: ",epoch," epoch_loss ",epoch_loss, " epoch_val_loss ",epoch_val_loss, flush=True)
        print("Total_loss ",epoch_loss, flush=True)

    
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
