
import os
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data.datapipes.iter import FileLister
from torch.utils.data import DataLoader
from torchvision.transforms import transforms

from .dataset import (
    ImageBlockDataIter,
    NpyReader,
    ShuffleIterableDataset,
)

def collate_fn(batch, return_label, single_channel):
    '''
    if num_channels_available == 1:
        inp = torch.stack([torch.from_numpy(np.expand_dims(batch[i],axis=0)) for i in range(len(batch))])
    else:
        inp = torch.stack([torch.from_numpy(batch[i]) for i in range(len(batch))])
    return inp
    '''
    if return_label:
        if single_channel:
            inp = torch.stack([torch.from_numpy(np.expand_dims(batch[i][0],axis=0)) for i in range(len(batch))])
            label = torch.stack([torch.from_numpy(np.expand_dims(batch[i][1],axis=0)) for i in range(len(batch))])
            #variables = []
            #variables.append(batch[0][2])
        else:
            inp = torch.stack([torch.from_numpy(batch[i][0]) for i in range(len(batch))])
            label = torch.stack([torch.from_numpy(np.expand_dims(batch[i][1],axis=0)) for i in range(len(batch))])
            #variables = batch[0][2]
                
        return (inp, label)
    else:
        if single_channel:
            inp = torch.stack([torch.from_numpy(np.expand_dims(batch[i][0],axis=0)) for i in range(len(batch))])
            #variables = []
            #variables.append(batch[0][1])
        else:
            inp = torch.stack([torch.from_numpy(batch[i][0]) for i in range(len(batch))])
            #variables = batch[0][1]

        return inp

class NativePytorchDataModule(torch.nn.Module):
    """Native pytorch data module for multi-source data.

    Args:
        dict_root_dirs (Dict): Dictionary of root directories for each source.
        dict_start_idx (Dict): Dictionary of start indices ratio (between 0.0 and 1.0) for each source.
        dict_end_idx (Dict): Dictionary of end indices ratio (between 0.0 and 1.0) for each source.
        dict_buffer_sizes (Dict): Dictionary of buffer sizes for each source.
        batch_size (int, optional): Batch size.
        num_workers (int, optional): Number of workers.
        pin_memory (bool, optional): Whether to pin memory.
        data_par_size (int, optional): the size of the data parallelism
    """

    def __init__(
        self,
        dict_root_dirs: Dict,
        dict_start_idx: Dict,
        dict_end_idx: Dict,
        dict_buffer_sizes: Dict,
        num_channels_available: Dict,
        num_channels_used: Dict,
        batch_size: int = 64,
        num_workers: int = 0,
        pin_memory: bool = False,
        data_par_size: int = 1,
        tile_size_x: int = 64,
        tile_size_y: int = 64,
        tile_size_z: int = 64,
        twoD: bool = True,
        return_label: bool = True,
        single_channel: bool = False,
    ):
        super().__init__()
        if num_workers > 1:
            raise NotImplementedError(
                "num_workers > 1 is not supported yet. Performance will likely degrage too with larger num_workers."
            )

        valid = dict_root_dirs.keys()
        assert len(dict_root_dirs) <= data_par_size, "the number of data parallel GPUs (data_par_size) needs to be at least equal to the number of datasets. Try to increase data_par_size"

        #print("len(dict_root_dirs)",len(dict_root_dirs))

        gx = os.environ.get("DATASET_GROUP_LIST", None)
        if gx is None:
            gx = ":".join(["%d"%(data_par_size//len(dict_root_dirs)),]*len(dict_root_dirs))
            os.environ["DATASET_GROUP_LIST"] = gx

        self.dict_root_dirs = dict_root_dirs
        self.dict_start_idx = dict_start_idx
        self.dict_end_idx = dict_end_idx
        self.dict_buffer_sizes = dict_buffer_sizes 
        self.batch_size = batch_size
        self.num_channels_available = num_channels_available
        self.num_channels_used = num_channels_used
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.data_par_size = data_par_size
        self.tile_size_x = tile_size_x
        self.tile_size_y = tile_size_y
        self.tile_size_z = tile_size_z
        self.twoD = twoD
        self.return_label = return_label
        self.single_channel = single_channel
        #for ssl-net data
        #self.dict_lister_trains = { k: list(FileLister(os.path.join(root_dir, ""))) for k, root_dir in dict_root_dirs.items() }
        #for label/tr8-data
        self.dict_lister_trains = { k: list(FileLister(os.path.join(root_dir, "imagesTr"))) for k, root_dir in dict_root_dirs.items() }

        self.dict_data_train: Optional[Dict] = None

    def setup(self, stage: Optional[str] = None):
        # load datasets only if they're not loaded already
        if not self.dict_data_train:
            gx = os.environ.get("DATASET_GROUP_LIST", None)
            group_list = list(map(lambda x: int(x), gx.split(":")))

            num_files = list()

            for i, k in enumerate(self.dict_lister_trains.keys()):
                lister_train = self.dict_lister_trains[k]
                files_per_gpu = (len(lister_train)-1)//group_list[i] + 1
                num_files.append(files_per_gpu)

            mx_files_per_gpu = max(num_files)
            dict_data_train = {}
            for i, k in enumerate(self.dict_lister_trains.keys()):
                lister_train = self.dict_lister_trains[k]
                m = mx_files_per_gpu * group_list[i]

                _lister_train = np.random.choice(lister_train, size=m, replace=True).tolist()

                if torch.distributed.is_initialized() and (torch.distributed.get_rank()==0 or torch.distributed.get_rank()==(torch.distributed.get_world_size()-1)):
                    print("rank ",torch.distributed.get_rank(),"lister_train reset:",k,len(lister_train), len(_lister_train),mx_files_per_gpu)

                lister_train = _lister_train
                start_idx = self.dict_start_idx[k]
                end_idx = self.dict_end_idx[k]
                buffer_size = self.dict_buffer_sizes[k]
                num_channels_available = self.num_channels_available[k]
                num_channels_used = self.num_channels_used[k]
                single_channel = self.single_channel
                return_label = self.return_label
                dict_data_train[k] = ShuffleIterableDataset(
                    ImageBlockDataIter(
                            NpyReader(
                                lister_train,
                                num_channels_available,
                                num_channels_used,
                                start_idx=start_idx,
                                end_idx=end_idx,
                                multi_dataset_training=False,
                                data_par_size = self.data_par_size,
                                twoD = False,
                                return_label = return_label,
                            ),
                        num_channels_available,
                        num_channels_used,
                        self.tile_size_x,
                        self.tile_size_y,
                        self.tile_size_z,
                        self.twoD,
                        return_label = return_label
                    ),
                    buffer_size
                )
            self.dict_data_train = dict_data_train
            
    def train_dataloader(self):
        if not torch.distributed.is_initialized():
            # Non-distributed case
            data_train = self.dict_data_train[list(self.dict_data_train.keys())[0]]  # Use first key
            return DataLoader(
                data_train,
                batch_size=self.batch_size,
                drop_last=True,
                num_workers=self.num_workers,
                pin_memory=self.pin_memory,
                collate_fn=lambda batch: collate_fn(batch, return_label=self.return_label, single_channel=self.single_channel),
            )
            
        assert torch.distributed.is_initialized()

        ddp_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

        gx = os.environ.get("DATASET_GROUP_LIST", None)
        group_list = list(map(lambda x: int(x), gx.split(":")))

        assert self.data_par_size == sum(group_list), "data_par_size, group_list: %d %d"%(self.data_par_size, sum(group_list))
        group_id = np.where(np.cumsum(group_list) > ddp_rank)[0][0]
        group_size = group_list[group_id]
        group_rank = ddp_rank - ([0] + np.cumsum(group_list).tolist())[group_id]

        for idx, k in enumerate(self.dict_data_train.keys()):
            if idx == group_id:
                data_train = self.dict_data_train[k]
                num_channels_available = self.num_channels_available[k]
                num_channels_used = self.num_channels_used[k]
                break
        '''
        if torch.distributed.get_rank()==0 or torch.distributed.get_rank()==(torch.distributed.get_world_size()-1):
                tmp = list(data_train)
                print("train loader rank ",torch.distributed.get_rank(),"len data_train", len(tmp))
        '''
        return DataLoader(
            data_train,
            batch_size=self.batch_size,
            drop_last=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            collate_fn=lambda batch: collate_fn(batch, return_label=self.return_label, single_channel=self.single_channel),
        )
