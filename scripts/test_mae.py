from datetime import timedelta
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'train_simple'))
import glob
import torch
import torch.nn as nn
import numpy as np
import nibabel as nib
from monai.metrics import SSIMMetric, MSEMetric
#from torch.utils.data import DataLoader, Dataset
from src.dataloaders.base.datamodule import NativePytorchDataModule
from src.arch import MAE
import torch.distributed as dist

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

def unpatchify(patchified_pixel_values, data, patch_size, twoD):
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

def main(device):
    # Model args - based on train_masked.py
    mae_patch_size = 2
    mae_embed_dim = 768
    mae_depth = 12
    mae_num_heads = 12
    mae_decoder_depth = 8
    mae_decoder_embed_dim = 576
    mae_decoder_num_heads = 16
    mae_mlp_ratio = 6
    mae_mlp_ratio_decoder = 4
    mae_drop_path = 0.0
    mae_drop_rate = 0.0
    mae_mask_ratio = 0.4
    mae_linear_decoder = False
    mae_twoD = False
    mae_in_chans = 1  # assuming single channel
    mae_img_size = [64, 64, 64]  # tile_size

    # Load model
    model = MAE(
        img_size=mae_img_size,
        patch_size=mae_patch_size,
        in_chans=mae_in_chans,
        embed_dim=mae_embed_dim,
        depth=mae_depth,
        num_heads=mae_num_heads,
        decoder_depth=mae_decoder_depth,
        decoder_embed_dim=mae_decoder_embed_dim,
        decoder_num_heads=mae_decoder_num_heads,
        mlp_ratio=mae_mlp_ratio,
        drop_path_rate=mae_drop_path,
        drop_rate=mae_drop_rate,
        mask_ratio=mae_mask_ratio,
        linear_decoder=mae_linear_decoder,
        twoD=mae_twoD,
        global_pool='no_reduce',
        class_token=False,
        mlp_ratio_decoder=mae_mlp_ratio_decoder,
        weight_init='skip',
    ).to(device)

    map_location = 'cpu'
    checkpoint_path = '/lustre/orion/world-shared/lrn075/anikat/checkpoints/xct-mae/xct_3d/xct_ssl_net_ps_2_mr_0.4_it_50.ckpt'
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict = checkpoint['model_state_dict']
    # Remove 'module.' prefix from keys
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    model.eval()

    # Data module
    dict_root_dirs = {'input': '/lustre/orion/world-shared/nro108/anikat/dataset/ssl_net/pretrain_test'}
    dict_start_idx = {'input': 0}
    dict_end_idx = {'input': 1}
    dict_buffer_sizes = {'input': 1}
    num_channels_available = 1
    num_channels_used = 1
    batch_size = 1
    num_workers = 0
    pin_memory = False
    data_par_size = 1
    tile_size_x = 64
    tile_size_y = 64
    tile_size_z = 64

    data_module = NativePytorchDataModule(
        dict_root_dirs=dict_root_dirs,
        dict_start_idx=dict_start_idx,
        dict_end_idx=dict_end_idx,
        dict_buffer_sizes=dict_buffer_sizes,
        num_channels_available=num_channels_available,
        num_channels_used=num_channels_used,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        data_par_size=data_par_size,
        tile_size_x=tile_size_x,
        tile_size_y=tile_size_y,
        tile_size_z=tile_size_z,
        twoD=False
    )
    
    data_module.setup()
    dataloader = data_module.train_dataloader()

    # Metrics
    mse_metric = MSEMetric(reduction='mean')
    ssim_metric = SSIMMetric(spatial_dims=3, data_range=1.0, win_size=11, reduction='mean')

    # For perceptual loss, use a simple MSE on downsampled features
    perceptual_net = nn.Sequential(
        nn.Conv3d(1, 64, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv3d(64, 128, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool3d((4, 4, 4))
    ).to(device)
    perceptual_net.eval()

    total_mse = 0
    total_ssim = 0
    total_perceptual = 0
    total_rmse = 0
    count = 0

    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            # data is [1,1,64,64,64]
            
            output, _ = model(data)
            # output is [1, 32768, 8], unpatchify to get full image
            reconstructed = unpatchify(output, data, mae_patch_size, mae_twoD)  # [1,1,64,64,64]
            #print(data.size(), output.size(), reconstructed.size())
            mse = mse_metric(reconstructed, data)
            ssim = ssim_metric(reconstructed, data)
            rmse = torch.sqrt(mse)

            # Perceptual
            feat_orig = perceptual_net(data)
            feat_recon = perceptual_net(reconstructed)
            perceptual_loss = nn.MSELoss()(feat_orig, feat_recon)

            total_mse += mse.item()
            total_ssim += ssim.item()
            total_perceptual += perceptual_loss.item()
            total_rmse += rmse.item()

            print(f"MSE: {mse.item()}, RMSE: {rmse.item()}, SSIM: {ssim.item()}, Perceptual Loss: {perceptual_loss.item()}")
            count += 1

    avg_mse = total_mse / count
    avg_ssim = total_ssim / count
    avg_perceptual = total_perceptual / count
    avg_rmse = total_rmse / count

    print(f"Average MSE: {avg_mse} on {count} samples")
    print(f"Average RMSE: {avg_rmse}")
    print(f"Average SSIM: {avg_ssim}")
    print(f"Average Perceptual Loss: {avg_perceptual}")

if __name__ == "__main__":
    try:
        os.environ['MASTER_ADDR'] = str(os.environ['HOSTNAME'])
        os.environ['MASTER_PORT'] = "29500"
        os.environ['WORLD_SIZE'] = os.environ['SLURM_NTASKS']
        os.environ['RANK'] = os.environ['SLURM_PROCID']

        world_size = int(os.environ['SLURM_NTASKS'])
        world_rank = int(os.environ['SLURM_PROCID'])
        local_rank = int(os.environ['SLURM_LOCALID'])

        torch.cuda.set_device(local_rank)
        device = torch.cuda.current_device()

        dist.init_process_group('nccl', timeout=timedelta(seconds=7200000), rank=world_rank, world_size=world_size)
    except KeyError:
        # For running without SLURM
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = '12345'
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '1'
        world_size = 1
        world_rank = 0
        local_rank = 0
        torch.cuda.set_device(local_rank)
        device = torch.cuda.current_device()
        dist.init_process_group('gloo', rank=0, world_size=1)

    main(device)
    dist.destroy_process_group()