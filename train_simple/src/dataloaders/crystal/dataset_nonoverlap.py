import math
import os
import random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import tifffile

class TiffReader(Dataset):
    def __init__(
        self,
        file_list,
        num_channels_available,
        num_channels_used,
        start_idx,
        end_idx,
        multi_dataset_training=False,
        data_par_size: int = 1,
        twoD: bool = False,
        return_label: bool = False,
        num_crops_per_volume: int = 512,
        tile_size: tuple = (64, 64, 64),
        split: str = 'train',
        train_start_idx: int = 0,
        train_end_idx: int = 200,
        val_start_idx: int = 200,
        val_end_idx: int = 500,
    ) -> None:
        super().__init__()
        self.num_channels_available = num_channels_available
        self.num_channels_used = num_channels_used
        start_idx = int(start_idx * len(file_list))
        end_idx = int(end_idx * len(file_list))
        file_list = file_list[start_idx:end_idx]
        self.file_list = [f for f in file_list if ".tiff" in f or ".tif" in f]
        self.multi_dataset_training = multi_dataset_training
        self.data_par_size = data_par_size
        self.twoD = twoD
        self.return_label = return_label
        self.num_crops_per_volume = num_crops_per_volume
        self.tile_size = tile_size
        self.split = split
        self.train_start_idx = train_start_idx
        self.train_end_idx = train_end_idx
        self.val_start_idx = val_start_idx
        self.val_end_idx = val_end_idx

        self.data = []
        for path in self.file_list:
            data = tifffile.imread(path).astype(np.float32)
            data = (data - data.min()) / (data.max() - data.min())
            d, h, w = data.shape
            tile_d, tile_h, tile_w = self.tile_size

            if self.return_label:
                data_path = Path(path)
                label_name = data_path.name.replace('REC_', 'mask_3D_ZYX_')
                label_path = data_path.parent / label_name
                label = tifffile.imread(str(label_path)).astype(np.float32)

            # Generate all non-overlapping crops
            all_crops = []
            for start_d in range(0, d - tile_d + 1, tile_d):
                for start_h in range(0, h - tile_h + 1, tile_h):
                    for start_w in range(0, w - tile_w + 1, tile_w):
                        cropped_data = data[start_d:start_d + tile_d, start_h:start_h + tile_h, start_w:start_w + tile_w]
                        coords = (start_d, start_h, start_w)
                        if self.return_label:
                            cropped_label = label[start_d:start_d + tile_d, start_h:start_h + tile_h, start_w:start_w + tile_w]
                            all_crops.append((cropped_data, cropped_label, coords))
                        else:
                            all_crops.append((cropped_data, None, coords))

            # Split based on split
            if self.split == 'train':
                self.data.extend(all_crops[self.train_start_idx:self.train_end_idx])
            elif self.split == 'val':
                self.data.extend(all_crops[self.val_start_idx:self.val_end_idx])
            else:
                self.data.extend(all_crops)  # For test or full

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        if self.return_label:
            data, label, coords = item
            return data, label, coords
        else:
            data, _, coords = item
            return data, coords