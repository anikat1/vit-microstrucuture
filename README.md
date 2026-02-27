# Goal
The purpose of this codebase is to provide a **Uniform Coding Framework** for the development of efficient computing and parallelism techniques for use in **large scale** Vision Transformer based models. The intention is to provide the building blocks for these different parallelism techniques in fashion that they can be easily integrated to use with various types of scientific data. Over time we will provide various end-to-end examples using these parallelism techniques with various added complexities.

## Building Blocks
We will provide examples for each efficient computing and parallelism techniques. The main building blocks for the techniques are in the **Attention** and **Feed-forward** functions, provided in the Attention class and MLP class in `train_simple/src/vision_transformer.py`. We ask that you use these functions as is and do not modify them, as these common building blocks will be used across the different applications.

Additional detail on these two classes (inputs, outputs, and arguments) will be provided in the future

## Installation
The package can be installed as:
`pip install -e .`

If you have access to Frontier supercomputer, activate the pre-configured Python environment:
```bash
source /lustre/orion/proj-shared/csc623/anikat1/torch-stable/bin/activate
```

Alternatively, you can clone an example conda environment via:
`conda create --clone /lustre/orion/bif146/world-shared/irl1/torch-stable --prefix /YOUR/PATH` 

## Repository Structure
vit-microstructure/
│
├── configs/
│   ├── crystal/     # Crystal structure configs
│   ├── mae/         # Masked Autoencoder pretraining configs
│   ├── sam/         # SAM baseline configs
│   └── unetr/       # UNETR finetuning configs
│
├── launch/
│   ├── mae_*.sh              # MAE pretraining job scripts
│   └── unetr/
│       └── unetr_*.sh        # UNETR finetuning job scripts
│
├── scripts/
│   ├── finetune_sam_unetr.py # SAM baseline finetuning
│   ├── evaluate_sam_unetr.py # SAM evaluation
│   └── *.py                  # Analysis and plotting utilities
│
└── train_simple/
    ├── *_masked.py           # Pretraining scripts (Masked Autoencoder)
    ├── *_unetr*.py           # Finetuning scripts (Segmentation with UNETR)
    ├── crystal/              # Crystal-specific training scripts
    │   └── *_unetr*.py       # UNETR finetuning on crystal data
    └── src/                  # Core modules (architecture, dataloaders, utils)


## Step 1: Launch Training job
```
cd /lustre/orion/world-shared/lrn098/anikat/vit-microstructure/

conda deactivate
sbatch launch/unetr/unetr_crystal.sh
```

## Monitoring Training Progress
```
ls -lt logs_new
```
- This lists logs from newest → oldest.
    ``` vi <latest_job_id>.o ```
    -- Inspect the output file to check completed epochs.

    -- If training has not reached max_epochs, re-submit the job using Step 1. 
    ``` vi <latest_job_id>.e ```

   --Check for runtime errors.
   --If empty (expected case), the job is healthy and can be continued.

## Step 2 (Optional): Modify Launch Script

- File: launch/unetr/unetr_xct.sh

- You may customize the following:

- PROJECT_NAME
    -- Change from LRN075 if using a different allocation.

    -- --nodes: Increase to scale training across more nodes.

    -- -t (walltime)

    -- extended partition: currently set to 8 hours (recommended).

    -- batch partition: limited to 2 hours, often only completes 1–2 epochs.

    -- -p (partition) 
        -- Options: extended or batch.

- PROJECT_DIR: Update if you copy the repo to a different location.

    -- Environment setup:

    -- ``source torch_stable/bin/activate (optional venv)``

    -- ``conda activate (Isaac’s conda environment — recommended)``

## Step 3 (Optional): Modify Training Configuration

- File: configs/crystal/base_config.yaml

- Key parameters you may want to adjust:

    -- max_epochs -> Increase for longer training runs.

    -- checkpoint_path -> Directory where .ckpt files are saved.

    -- checkpoint_filename --> checkpoint_filename_for_loading, Keep identical if overwriting the same checkpoint.

    -- inference_path -> Directory where inference outputs are stored.

    -- resume_from_checkpoint (IMPORTANT)

        --False → fresh fine-tuning run

        --True → resume training when re-submitting jobs

    -- freeze_encoder

        --False → full fine-tuning (ViT + UNETR)

        --True → fine-tune UNETR decoder only

    --Optimization:

        -- learning_rate

        -- optimizer

        -- scheduler

        -- warmup_steps
    
## For Baseline Run (SAM)

```
# train
python scripts/finetune_sam_unetr.py --config configs/sam/base_config.yaml

# test
python scripts/evaluate_sam_unetr.py --config configs/sam/test_config.yaml
```

## Notes & Best Practices

- Training often requires multiple SLURM submissions to reach full epochs.

- Always verify resume_from_checkpoint=True before re-submitting.

- Monitor .o logs rather than relying solely on SLURM job status.

- Avoid modifying train_crystal_unetr.py unless necessary.
