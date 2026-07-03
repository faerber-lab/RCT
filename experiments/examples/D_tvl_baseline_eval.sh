#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem-per-cpu=15G
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --job-name=D_tvl_baseline_eval
#SBATCH --output=/path/to/workspace/paper/outputs/slurm-%j.out

module load release/24.04 GCC/12.3.0 OpenMPI/4.1.5
module load PyTorch/2.1.2
source /path/to/workspace/TVL-dataset/tvl/tvl_env/bin/activate

OUTPUT_DIR=/path/to/workspace/paper/outputs/$SLURM_JOB_NAME-$SLURM_JOB_ID
MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
mkdir -p $OUTPUT_DIR

echo "REPO_DIR  : /path/to/workspace/paper/code/tvl/tvl_enc"
echo "DATA_DIR  : /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "PORT      : $MASTER_PORT"

cd /path/to/workspace/paper/code/tvl/tvl_enc

# ---- skip_train: use externally-provided checkpoint ----
CKPT=/path/to/workspace/paper/outputs/tvl_baseline_orig-3548134/tvl_vitbase_baseline/checkpoint-acc1.pth
if [ ! -f "$CKPT" ]; then
    echo "checkpoint not found: $CKPT"
    exit 1
fi
echo "using existing checkpoint: $CKPT"

# ---- post-train evaluation ----
echo ""
echo "=================================================================="
echo "Evaluation (per-dataset, separate candidate pools)"
echo "=================================================================="

echo ""
echo "--- eval dataset: ssvtp ---"
echo "  Touch-Vision Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile vision \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets ssvtp --seed 42 \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

echo "  Touch-Language Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile text \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets ssvtp --seed 42 \
    --similarity_thres 0.6356450319 0.8591097295 0.8927201033 0.9208499491 \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

echo ""
echo "--- eval dataset: hct ---"
echo "  Touch-Vision Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile vision \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets hct --seed 42 \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

echo "  Touch-Language Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile text \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets hct --seed 42 \
    --similarity_thres 0.6356450319 0.8591097295 0.8927201033 0.9208499491 \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

# RCT eval with caption variant: test_matholdout_K20_union.csv

echo ""
echo "--- eval dataset: rct ---"
echo "  Touch-Vision Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile vision \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets rct --seed 42 \
    --rct_test_csv test_matholdout_K20_union.csv \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

echo "  Touch-Language Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile text \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets rct --seed 42 \
    --similarity_thres 0.6356450319 0.8591097295 0.8927201033 0.9208499491 \
    --rct_test_csv test_matholdout_K20_union.csv \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

# Combined-pool eval: --datasets ssvtp hct

echo ""
echo "--- eval dataset: ssvtp hct ---"
echo "  Touch-Vision Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile vision \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets ssvtp hct --seed 42 \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

echo "  Touch-Language Acc"
python -m tools.visualize_affinity \
    --checkpoint_path $CKPT \
    --visualize_test --not_visualize --evaluate_all \
    --active_modality_names tactile text \
    --tactile_model vit_base_patch16_224 \
    --no_text_prompt \
    --datasets ssvtp hct --seed 42 \
    --similarity_thres 0.6356450319 0.8591097295 0.8927201033 0.9208499491 \
    --datasets_dir /path/to/workspace/paper/dataset/TVL-revise/tvl_dataset

echo ""
echo "DONE: D_tvl_baseline_eval"
