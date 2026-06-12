#!/bin/bash
#===============================================================================
# SLURM Evaluation Job — Serengeti Classifier
# Cluster: CCDS GPU CLUSTER TC2 (NTU)
#===============================================================================

#SBATCH --partition=MGPU-TC2
#SBATCH --qos=normal
#SBATCH --job-name=serengeti-eval
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00

echo "============================================================"
echo "Job started  : $(date)"
echo "Job ID       : $SLURM_JOB_ID"
echo "============================================================"

WORK_DIR="$HOME/Codes/serengeti"
cd "$WORK_DIR" || { echo "ERROR: $WORK_DIR not found"; exit 1; }

mkdir -p logs

module load anaconda
module load cuda/12.8.0
eval "$(conda shell.bash hook)"
conda activate serengeti

export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export PYTHONPATH="$WORK_DIR/src:$PYTHONPATH"

echo "============================================================"
echo "Starting evaluation..."
echo "============================================================"

python src/evaluate.py

EXIT_CODE=$?

echo "============================================================"
echo "Job finished : $(date)"
echo "Exit code    : $EXIT_CODE"
echo "============================================================"

exit $EXIT_CODE