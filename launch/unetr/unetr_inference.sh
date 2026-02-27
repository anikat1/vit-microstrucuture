#!/bin/bash
#SBATCH -A LRN075
#SBATCH -J unetr_infer
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=7
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o unetr_infer-%j.out
#SBATCH -e unetr_infer-%j.out

[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES


#ulimit -n 65536


#source miniconda
source  /lustre/orion/csc550/world-shared/anika/miniconda3/bin/activate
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
export PYTHONPATH=$PWD:$PYTHONPATH

time srun -n $((SLURM_JOB_NUM_NODES*8)) \
python ../../train_simple/inference_crystal_unetr.py ../../configs/unetr/infer_config.yaml
