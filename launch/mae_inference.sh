#!/bin/bash
#SBATCH -A NRO108
#SBATCH -J mae_inference
#SBATCH --nodes=4
#SBATCH --gres=gpu:8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o mae_inference-%j.out
#SBATCH -e mae_inference-%j.out
#SBATCH -p extended

[ -z $JOBID ] && JOBID=$SLURM_JOB_ID
[ -z $JOBSIZE ] && JOBSIZE=$SLURM_JOB_NUM_NODES


#ulimit -n 65536


#source miniconda
source  /lustre/orion/csc550/world-shared/anika/miniconda3/bin/activate
#conda activate /lustre/orion/bif146/world-shared/irl1/torch-stable
conda activate /lustre/orion/bif146/world-shared/irl1/flash-attention-torch25
module load rocm/6.2.0 libtool
export LD_LIBRARY_PATH=/lustre/orion/world-shared/stf218/junqi/climax/rccl-plugin-rocm6/lib/:/opt/rocm-6.2.0/lib:    $LD_LIBRARY_PATH
#module load rocm/5.7.0 libtool
#export LD_LIBRARY_PATH=/lustre/orion/stf006/proj-shared/irl1/REBUILD_11-7-23/aws-ofi-rccl/src/.libs/:${LD_LIBRARY_PATH}
#export FI_MR_CACHE_MONITOR=userfaultfd
#export NCCL_NET_GDR_LEVEL=3
#
#
#
#export NCCL_IB_DISABLE=1
#
#export NCCL_P2P_LEVEL=SYS
#export FI_CXI_ATS=0
#
#export NCCL_CROSS_NIC=1





export MIOPEN_DISABLE_CACHE=1
export NCCL_PROTO=Simple
export MIOPEN_USER_DB_PATH=/tmp/$JOBID
mkdir -p $MIOPEN_USER_DB_PATH


export OMP_NUM_THREADS=7
export PYTHONPATH=$PWD:$PYTHONPATH

time srun -n $((SLURM_JOB_NUM_NODES*8)) \
python ../train_simple/inference_masked.py ../configs/mae/base_config.yaml
