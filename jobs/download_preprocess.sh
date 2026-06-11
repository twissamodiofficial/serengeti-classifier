#!/bin/bash
#===============================================================================
# SLURM Job — Download + Preprocess Serengeti Images
# Cluster: CCDS GPU CLUSTER TC2 (NTU)
#===============================================================================

#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --job-name=serengeti-prep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00

#===============================================================================
# SETUP
#===============================================================================

echo "============================================================"
echo "Job started  : $(date)"
echo "Node         : $SLURMD_NODENAME"
echo "Job ID       : $SLURM_JOB_ID"
echo "============================================================"

mkdir -p logs

WORK_DIR="$HOME/Codes/serengeti"
cd "$WORK_DIR" || { echo "ERROR: $WORK_DIR not found"; exit 1; }
echo "Working dir  : $(pwd)"

#===============================================================================
# LOAD MODULES + ACTIVATE ENV
#===============================================================================

module load anaconda
eval "$(conda shell.bash hook)"
conda activate serengeti

if [ $? -ne 0 ]; then
    echo "ERROR: Could not activate serengeti env"
    echo "Run setup_env.sh on head node first"
    exit 1
fi

#===============================================================================
# VERIFY ENVIRONMENT
#===============================================================================

python - <<'EOF'
import cv2, torch, torchvision, pandas, requests, wandb
print(f"opencv       : {cv2.__version__}")
print(f"torch        : {torch.__version__}")
print(f"torchvision  : {torchvision.__version__}")
print(f"pandas       : {pandas.__version__}")
print(f"requests     : {requests.__version__}")
print(f"wandb        : {wandb.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
print("Environment OK")
EOF

if [ $? -ne 0 ]; then
    echo "ERROR: Environment verification failed"
    exit 1
fi

#===============================================================================
# RUN DOWNLOAD + PREPROCESS
#===============================================================================

echo "============================================================"
echo "Starting download and preprocess..."
echo "============================================================"

python src/download_and_preprocess.py \
    --manifest data/dataset_manifest.csv \
    --out_dir data/processed \
    --workers 8 \
    --blur_threshold 100.0

EXIT_CODE=$?

echo "============================================================"
echo "Job finished : $(date)"
echo "Exit code    : $EXIT_CODE"
echo "============================================================"

exit $EXIT_CODE