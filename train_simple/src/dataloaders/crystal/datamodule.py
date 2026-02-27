import os
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data.datapipes.iter import FileLister
from torch.utils.data import DataLoader
from torchvision.transforms import transforms
from functools import partial

from .dataset import (
    TiffReader,
)

def collate_fn(batch, return_label, single_channel):
    if return_label:
        if single_channel:
            inp = torch.stack([torch.from_numpy(np.expand_dims(batch[i][0], axis=0)) for i in range(len(batch))])
            label = torch.stack([torch.from_numpy(np.expand_dims(batch[i][1], axis=0)) for i in range(len(batch))])
            coords = torch.stack([torch.from_numpy(np.expand_dims(batch[i][2], axis=0)) for i in range(len(batch))])
        else:
            inp = torch.stack([torch.from_numpy(batch[i][0]) for i in range(len(batch))])
            label = torch.stack([torch.from_numpy(np.expand_dims(batch[i][1], axis=0)) for i in range(len(batch))])
            coords = torch.stack([torch.from_numpy(np.expand_dims(batch[i][2], axis=0)) for i in range(len(batch))])
        
        return (inp, label, coords)
    else:
        if single_channel:
            inp = torch.stack([torch.from_numpy(np.expand_dims(batch[i][0], axis=0)) for i in range(len(batch))])
        else:
            inp = torch.stack([torch.from_numpy(batch[i][0]) for i in range(len(batch))])
        coords = torch.stack([torch.from_numpy(np.expand_dims(batch[i][2], axis=0)) for i in range(len(batch))])
        
        return inp, coords

class NativePytorchDataModule(torch.nn.Module):
    """Native pytorch data module for multi-source data."""

    def __init__(
        self,
        dict_root_dirs: Dict[str, str],
        dict_start_idx: Dict[str, float],
        dict_end_idx: Dict[str, float],
        dict_buffer_sizes: Dict[str, int],
        batch_size: int,
        num_workers: int,
        pin_memory: bool,
        data_par_size: int = 1,
        num_channels_available: Optional[Dict[str, int]] = None,
        num_channels_used: Optional[Dict[str, int]] = None,
        tile_size: tuple = (64, 64, 64),
        patch_size: int = 2,
        twoD: bool = False,
        single_channel: bool = True,
        label_suffix: Optional[Dict[str, str]] = None,
        num_train_crops: int = 50,
        num_val_crops: int = 300,
        train_start_idx: int = 0,
        train_end_idx: int = 200,
        val_start_idx: int = 200,
        val_end_idx: int = 500,
        train_stride: int = 32,
        val_stride: int = 32,
    ):
        super().__init__()
        self.dict_root_dirs = dict_root_dirs
        self.dict_start_idx = dict_start_idx
        self.dict_end_idx = dict_end_idx
        self.dict_buffer_sizes = dict_buffer_sizes
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.data_par_size = data_par_size
        self.num_channels_available = num_channels_available
        self.num_channels_used = num_channels_used
        self.tile_size = tile_size
        self.patch_size = patch_size
        self.twoD = twoD
        self.single_channel = single_channel
        self.label_suffix = label_suffix
        self.num_train_crops = num_train_crops
        self.num_val_crops = num_val_crops
        self.train_start_idx = train_start_idx
        self.train_end_idx = train_end_idx
        self.val_start_idx = val_start_idx
        self.val_end_idx = val_end_idx
        self.train_stride = train_stride
        self.val_stride = val_stride

    def setup(self, stage: Optional[str] = None):
        # Create datasets
        self.train_datasets = {}
        self.val_datasets = {}
        #self.test_datasets = {}

        for key in self.dict_root_dirs:
            root_dir = self.dict_root_dirs[key]
            start_idx = self.dict_start_idx[key]
            end_idx = self.dict_end_idx[key]
            buffer_size = self.dict_buffer_sizes[key]
            num_channels_available = self.num_channels_available[key]
            num_channels_used = self.num_channels_used[key]

            # List all .tiff files in the directory that are REC_ (images)
            file_list = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.startswith('REC_') and (f.endswith('.tiff') or f.endswith('.tif'))]

            # For training, use start_idx to end_idx
            train_dataset = TiffReader(
                file_list=file_list,
                num_channels_available=num_channels_available,
                num_channels_used=num_channels_used,
                start_idx=start_idx,
                end_idx=end_idx,
                data_par_size=self.data_par_size,
                twoD=self.twoD,
                return_label=True,
                num_crops_per_volume=512,  # All non-overlapping crops
                tile_size=self.tile_size,
                split='train',
                train_start_idx=self.train_start_idx,
                train_end_idx=self.train_end_idx,
                val_start_idx=self.val_start_idx,
                val_end_idx=self.val_end_idx,
                train_stride=self.train_stride,
                val_stride=self.val_stride,
            )
            self.train_datasets[key] = train_dataset

            # For validation, perhaps use a different split, but for simplicity, use the same
            val_dataset = TiffReader(
                file_list=file_list,
                num_channels_available=num_channels_available,
                num_channels_used=num_channels_used,
                start_idx=start_idx,
                end_idx=end_idx,
                data_par_size=self.data_par_size,
                twoD=self.twoD,
                return_label=True,
                num_crops_per_volume=512,
                tile_size=self.tile_size,
                split='val',
                train_start_idx=self.train_start_idx,
                train_end_idx=self.train_end_idx,
                val_start_idx=self.val_start_idx,
                val_end_idx=self.val_end_idx,
                train_stride=self.train_stride,
                val_stride=self.val_stride,
            )
            self.val_datasets[key] = val_dataset

    def train_dataloader(self):
        return DataLoader(
            self.train_datasets['input'],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=partial(collate_fn, return_label=True, single_channel=self.single_channel),
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_datasets['input'],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=partial(collate_fn, return_label=True, single_channel=self.single_channel),
        )