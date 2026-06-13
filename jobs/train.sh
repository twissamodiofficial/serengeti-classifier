#!/bin/bash
#===============================================================================
# SLURM Training Job — Serengeti Classifier
# Cluster: CCDS GPU CLUSTER TC2 (NTU)
#===============================================================================

#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --job-name=serengeti-train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00

#===============================================================================
# SETUP
#===============================================================================

echo "============================================================"
echo "Job started  : $(date)"
echo "Node         : $SLURMD_NODENAME"
echo "Job ID       : $SLURM_JOB_ID"
echo "GPU          : $CUDA_VISIBLE_DEVICES"
echo "============================================================"

WORK_DIR="$HOME/Codes/serengeti"
cd "$WORK_DIR" || { echo "ERROR: $WORK_DIR not found"; exit 1; }

mkdir -p logs
mkdir -p checkpoints

echo "Working dir  : $(pwd)"

#===============================================================================
# LOAD MODULES
#===============================================================================

module load anaconda
module load cuda/12.8.0
eval "$(conda shell.bash hook)"
conda activate serengeti

# Fix libstdc++ conflict
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONPATH="$WORK_DIR/src:$PYTHONPATH"

if [ $? -ne 0 ]; then
    echo "ERROR: Could not activate serengeti env"
    exit 1
fi

#===============================================================================
# VERIFY CUDA
#===============================================================================

python - <<'EOF'
import torch
print(f"torch         : {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"device        : {torch.cuda.get_device_name(0)}")
else:
    raise RuntimeError("CUDA not available")
EOF

if [ $? -ne 0 ]; then
    echo "ERROR: CUDA verification failed"
    exit 1
fi

echo "CUDA verified ✓"

#===============================================================================
# RUN TRAINING
# - WORK_DIR is the working directory so config paths resolve correctly
# - PYTHONPATH includes src/ so train.py can import dataset and config
#===============================================================================

export PYTHONPATH="$WORK_DIR/src:$PYTHONPATH"

echo "============================================================"
echo "Starting training..."
echo "============================================================"

python src/run.py --config ${CONFIG:-src/config.py}

EXIT_CODE=$?

echo "============================================================"
echo "Job finished : $(date)"
echo "Exit code    : $EXIT_CODE"
echo "============================================================"

exit $EXIT_CODE