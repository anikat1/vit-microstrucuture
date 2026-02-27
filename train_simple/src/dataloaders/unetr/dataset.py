# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import math
import os
import random
from PIL import Image
import numpy as np
import torch
from torch.utils.data import IterableDataset
from pathlib import Path
import nibabel as nib

class NpyReader(IterableDataset):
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
    ) -> None:
        super().__init__()
        self.num_channels_available = num_channels_available
        self.num_channels_used = num_channels_used
        start_idx = int(start_idx * len(file_list))
        end_idx = int(end_idx * len(file_list))
        file_list = file_list[start_idx:end_idx]
        self.file_list = [f for f in file_list if ".pkl" not in f]
        self.multi_dataset_training = multi_dataset_training
        self.data_par_size = data_par_size
        self.twoD = twoD
        self.return_label = return_label
        #if torch.distributed.get_rank()==0 or torch.distributed.get_rank()==(torch.distributed.get_world_size()-1):
        #    print("rank", torch.distributed.get_rank(), "file_list:", len(self.file_list), self.file_list[0])
        

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            assert torch.distributed.is_initialized()
            class dummy:
                num_workers = 1
                id = 0
            worker_info = dummy()
            iter_start = 0
            iter_end = len(self.file_list)

        else:
            if not torch.distributed.is_initialized():
                ddp_rank = 0
                self.data_par_size = 1
            else:

                ddp_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

            num_workers_per_ddp = worker_info.num_workers
            assert num_workers_per_ddp == 1
            if self.multi_dataset_training:
                gx = os.environ.get("DATASET_GROUP_LIST", None)
                group_list = list(map(lambda x: int(x), gx.split(":")))
                group_id = np.where(np.cumsum(group_list) > ddp_rank)[0][0]
                group_size = group_list[group_id]
                group_rank = ddp_rank - ([0] + np.cumsum(group_list).tolist())[group_id]
                num_shards = group_size
                rank = group_rank
            else:
                num_shards = num_workers_per_ddp * self.data_par_size
                rank = ddp_rank
            per_worker = int(math.floor(len(self.file_list) / float(num_shards)))
            if per_worker == 0:
                self.file_list = (self.file_list * math.ceil(num_shards/len(self.file_list)))[:num_shards]
                per_worker = 1
            assert per_worker > 0
            worker_id = rank * num_workers_per_ddp + worker_info.id
            iter_start = worker_id * per_worker
            iter_end = iter_start + per_worker

        #print ("global rank %d: ddp rank %d iter_start,iter_end = %d %d"%(torch.distributed.get_rank(), ddp_rank,iter_start, iter_end))
        for idx in range(iter_start, iter_end):
            path = self.file_list[idx]
            assert self.num_channels_used == 1, "unet dataloader, not set up to use more than one channel"
            #print ("global rank %d: ddp rank %d NpyReader: %s"%(torch.distributed.get_rank(), ddp_rank, path))
            if self.num_channels_used == 1:
                im_data = nib.load(path).get_fdata() #3d nii data
                data = np.array(im_data).astype(np.float32)
                data = (data - data.min()) / (data.max() - data.min())
            if self.return_label:
                data_path = Path(path)
                path2 = data_path.parent.absolute()
                path3 = path2.parent.absolute()
                label_stem = data_path.stem.split('image')[-1]
                path4= os.path.join(path3,'labelsTr', "label"+label_stem+".nii")
                label = nib.load(path4)
                label = np.array(label.dataobj).astype(np.int64)
                label = label - 1 # subtract 1 as original labels are [1,4], new will be [0,3]
                '''
                if self.crop_size>1:
                    cropped_slices = []
                    top = int((label.shape[1]-self.crop_size)/2)
                    left = int((label.shape[2]-self.crop_size)/2) 
                    for i in range(label.shape[0]):  # Iterate over Z slices
                        image_tensor = torch.tensor(label[i], dtype=torch.float32)
                        cropped = TF.crop(image_tensor, top=top, left=left, height=self.crop_size, width=self.crop_size)
                        cropped_slices.append(cropped)
                    cropped_slices = torch.stack(cropped_slices)
                    label = cropped_slices.numpy()
                '''
            if self.num_channels_used == 1:
                #if torch.distributed.get_rank()==0 or torch.distributed.get_rank()==(torch.distributed.get_world_size()-1):
                #    print("rank", torch.distributed.get_rank(), 'return_label', self.return_label, 'data', data.shape, 'label', label.shape)
                if self.return_label:
                    yield np.expand_dims(data,axis=0), label, path
                else:
                    yield np.expand_dims(data,axis=0), path
            else:
                if self.return_label:
                    yield data, label,path
                else:
                    yield data,path

class ImageBlockDataIter(IterableDataset):
    def __init__(
        self, dataset: NpyReader, num_channels_available: int = 1, 
        num_channels_used: int = 1, tile_size_x: int = 64, 
        tile_size_y: int = 64, tile_size_z: int = 64, 
        twoD: bool = True, return_label: bool = False,
    ) -> None:
        super().__init__()
        self.dataset = dataset
        self.num_channels_available = num_channels_available
        self.num_channels_used = num_channels_used
        self.twoD = twoD
        self.tile_size_x = tile_size_x
        self.tile_size_y = tile_size_y
        self.tile_size_z = tile_size_z
        self.return_label = return_label   

    def __iter__(self):
        if self.return_label:
            for (data,label,path) in self.dataset:
                num_blocks_x = data.shape[1]//self.tile_size_x
                num_blocks_y = data.shape[2]//self.tile_size_y
                num_blocks_z = data.shape[3]//self.tile_size_z
                
                #Total Tiles Evenly Spaced    
                #channels, datalen_x, datalen_y, datalen_z = data.shape
                #if torch.distributed.get_rank()==0 or torch.distributed.get_rank()==(torch.distributed.get_world_size()-1):
                #    print("image block rank", torch.distributed.get_rank(), path)
                               
                for ii in range(num_blocks_x):
                    for jj in range(num_blocks_y):
                        for kk in range(num_blocks_z):
                            if self.twoD:
                                for kkk in range(self.tile_size_z):
                                    if self.num_channels_available == 1:
                                        yield data[ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kkk+kk*self.tile_size_z], label[ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kkk+kk*self.tile_size_z], path
                                    else:
                                        yield data[0:self.num_channels_used, ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kkk+kk*self.tile_size_z],label[ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kkk+kk*self.tile_size_z], path
                            else:
                                if self.num_channels_available == 1:
                                    yield data[0,ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kk*self.tile_size_z:self.tile_size_z+kk*self.tile_size_z], label[ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kk*self.tile_size_z:self.tile_size_z+kk*self.tile_size_z], path
                                else:
                                    yield data[0:self.num_channels_used,ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kk*self.tile_size_z:self.tile_size_z+kk*self.tile_size_z], label[ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kk*self.tile_size_z:self.tile_size_z+kk*self.tile_size_z], path    

        else:
            for data, path in self.dataset:
                if self.num_channels_available == 1:
                    num_blocks_x = data.shape[0]//self.tile_size_x
                    num_blocks_y = data.shape[1]//self.tile_size_y
                    num_blocks_z = data.shape[2]//self.tile_size_z
                else:
                    num_blocks_x = data.shape[1]//self.tile_size_x
                    num_blocks_y = data.shape[2]//self.tile_size_y
                    num_blocks_z = data.shape[3]//self.tile_size_z

                for ii in range(num_blocks_x):
                    for jj in range(num_blocks_y):
                        for kk in range(num_blocks_z):
                            if self.twoD:
                                for kkk in range(self.tile_size_z): 
                                    if self.num_channels_available == 1:
                                        yield data[ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kkk+kk*self.tile_size_z], path
                                    else:
                                        yield data[0:self.num_channels_used, ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kkk+kk*self.tile_size_z], path
                            else:
                                if self.num_channels_available == 1:
                                    yield data[0,ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kk*self.tile_size_z:self.tile_size_z+kk*self.tile_size_z], path
                                else:
                                    yield data[0:self.num_channels_used,ii*self.tile_size_x:self.tile_size_x+ii*self.tile_size_x, jj*self.tile_size_y:self.tile_size_y+jj*self.tile_size_y, kk*self.tile_size_z:self.tile_size_z+kk*self.tile_size_z], path
           
class ShuffleIterableDataset(IterableDataset):
    def __init__(self, dataset, buffer_size: int) -> None:
        super().__init__()
        assert buffer_size > 0
        self.dataset = dataset
        self.buffer_size = buffer_size

    def __iter__(self):
        buf = []

        for x in self.dataset:
            if len(buf) == self.buffer_size:
                idx = random.randint(0, self.buffer_size - 1)
                yield buf[idx]
                buf[idx] = x
            else:
                buf.append(x)
        random.shuffle(buf)
        while buf:
            yield buf.pop()

