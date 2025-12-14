#!/bin/bash
ENV_NAME="alex_work"

export NNODES=1
export NPROC_PER_NODE=4
export CUDA_VISIBLE_DEVICES=0,1,2,3
export PATH=~/local_cuda/bin:$PATH
export LD_LIBRARY_PATH=~/local_cuda/lib64:$LD_LIBRARY_PATH
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=29511

# (optional) make NCCL less chatty / robust on single node
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=WARN

source "$(conda info --base)/etc/profile.d/conda.sh"
conda deactivate
conda activate "$ENV_NAME"

# ensure the env's bin is first
export PATH="/share/miniconda3/envs/.asm-emnlp/bin:$PATH"

cd ~/llamafac/LLaMA-Factory

export HF_TOKEN=
export WANDB_API_KEY=

# LLaMA-Factory: force torchrun launcher
export FORCE_TORCHRUN=1

# New YAML + resume from checkpoint directory
CFG="examples/x86_llvm_O0.yaml"
OUTDIR="saves/x86-to-llvm-o0"

# If OUTDIR exists, resume from it; otherwise, just start fresh (the CLI will create it)
if [ -d "$OUTDIR" ]; then
  echo "Resuming from checkpoint dir: $OUTDIR"
  llamafactory-cli train "$CFG" --resume_from_checkpoint "$OUTDIR"
else
  llamafactory-cli train "$CFG"
fi

# On successful completion, clean up the save dir (keeps your previous behavior, but pointed to new path)
if [ $? -eq 0 ]; then
    rm -rf "$OUTDIR"
fi