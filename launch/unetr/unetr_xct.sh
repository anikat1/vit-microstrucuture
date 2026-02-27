#!/bin/bash
#SBATCH -A LRN098
#SBATCH -J unetr_xct_finetune
#SBATCH --nodes=2
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -t 2:00:00
#SBATCH -p batch
#SBATCH -o ../logs_xct/unetr_xct_ft-%j.o
#SBATCH -e ../logs_xct/unetr_xct_ft-%j.e


[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES

NUM_NODES=$SLURM_JOB_NUM_NODES

# Calculate total number of tasks (NUM_NODES * 8 GPUs per node)
NUM_TASKS=$((NUM_NODES * 8))

#ulimit -n 65536
PROJECT_DIR="/lustre/orion/world-shared/lrn075/anikat/vit-material"
cd "${PROJECT_DIR}"

# Initialize conda
source /autofs/nccs-svm1_sw/frontier/miniforge3/23.11.0-0/etc/profile.d/conda.sh

# Activate base torch environment
source /lustre/orion/proj-shared/csc623/anikat1/torch-stable/bin/activate

# Activate flash attention environment
conda activate /lustre/orion/bif146/world-shared/irl1/flash-attention-torch25
#Stable conda environment
#conda activate /lustre/orion/bif146/world-shared/irl1/torch-stable

module load PrgEnv-gnu
module load gcc/12.2.0

module load rocm/6.2.0 libtool
export LD_LIBRARY_PATH=/lustre/orion/world-shared/stf218/junqi/climax/rccl-plugin-rocm6/lib/:/opt/rocm-6.2.0/lib:$LD_LIBRARY_PATH
#Stable conda environment
#module load rocm/5.7.0 libtool
#export LD_LIBRARY_PATH=/lustre/orion/world-shared/stf218/atsaris/env_test_march/rccl/build:/lustre/orion/world-shared/stf218/atsaris/env_test_march/rccl-plugin-rocm570/lib/:/opt/cray/libfabric/1.15.2.0/lib64/:/opt/rocm-5.7.0/lib:$LD_LIBRARY_PATH

export MIOPEN_DISABLE_CACHE=1
export NCCL_PROTO=Simple
export MIOPEN_USER_DB_PATH=/tmp/$JOBID
mkdir -p $MIOPEN_USER_DB_PATH


export OMP_NUM_THREADS=7
export PYTHONPATH=$PWD/train_simple:$PWD:$PYTHONPATH

time srun -n $((SLURM_JOB_NUM_NODES*8)) \
python train_simple/train_unetr.py configs/unetr/base_config.yaml
