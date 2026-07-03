"""Read experiments.yaml and emit one slurm script per experiment.

Each generated script mirrors the structure of the scripts in examples/:
  - SBATCH headers (paths centralized to paper/outputs/)
  - module load + venv activate
  - (optional) train block via torch.distributed.run main_pretrain.py
  - post-train eval block: for each entry in `eval_on`, run two
    visualize_affinity calls (tactile-vision + tactile-text retrieval).

If `skip_train: true`, only the eval block runs and `train_ckpt` is used
as the checkpoint path. Useful for re-evaluating Step 1's baseline on new
eval datasets (e.g. RCT) without retraining.

Usage:
    cd paper/slurm
    python gen_experiments.py                 # writes generated/<name>.sh
    python gen_experiments.py --print-sbatch  # also print sbatch commands
"""
import argparse
import os
import sys
import yaml


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GENERATED_DIR = os.path.join(SCRIPT_DIR, "generated")


SBATCH_HEADER = """#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem-per-cpu={mem_per_cpu}
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time={time}
#SBATCH --job-name={job_name}
#SBATCH --output={output_root}/slurm-%j.out
"""


PROLOGUE = """
module load release/24.04 GCC/12.3.0 OpenMPI/4.1.5
module load PyTorch/2.1.2
source {venv_path}/bin/activate

OUTPUT_DIR={output_root}/$SLURM_JOB_NAME-$SLURM_JOB_ID
MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1])")
mkdir -p $OUTPUT_DIR

echo "REPO_DIR  : {repo_dir}"
echo "DATA_DIR  : {data_dir}"
echo "OUTPUT_DIR: $OUTPUT_DIR"
echo "PORT      : $MASTER_PORT"

cd {repo_dir}
"""


TRAIN_BLOCK = """
# ---- train ----
WANDB_MODE=disabled CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 \\
python -m torch.distributed.run --nproc_per_node=1 --master_port=$MASTER_PORT main_pretrain.py \\
    --batch_size {batch_size} \\
    --epochs {epochs} \\
    --warmup_epochs {warmup_epochs} \\
    --weight_decay 0.05 \\
    --datasets {datasets_str} \\
    --active_modality_names vision tactile text \\
    --find_unused_parameters \\
    --multi_epochs_dataloader \\
    --log_name {log_name} \\
    --shuffle_text \\
    --no_text_prompt \\
    --replace_synonyms \\
    --use_not_contact \\
    --num_workers {cpus} \\
    --tactile_model {tactile_model} \\
    --blr {blr} \\
    {rct_train_args}{importance_sampling_args}\\
    --datasets_dir {data_dir} \\
    --output_dir $OUTPUT_DIR

CKPT=$OUTPUT_DIR/{log_name}/checkpoint-acc1.pth
if [ ! -f "$CKPT" ]; then
    echo "checkpoint not found: $CKPT"
    ls -la $OUTPUT_DIR
    exit 1
fi
"""


EVAL_CKPT_ONLY = """
# ---- skip_train: use externally-provided checkpoint ----
CKPT={train_ckpt}
if [ ! -f "$CKPT" ]; then
    echo "checkpoint not found: $CKPT"
    exit 1
fi
echo "using existing checkpoint: $CKPT"
"""


EVAL_HEADER = """
# ---- post-train evaluation ----
echo ""
echo "=================================================================="
echo "Evaluation (per-dataset, separate candidate pools)"
echo "=================================================================="
"""


EVAL_ONE_DATASET = """
echo ""
echo "--- eval dataset: {ds} ---"
echo "  Touch-Vision Acc"
python -m tools.visualize_affinity \\
    --checkpoint_path $CKPT \\
    --visualize_test --not_visualize --evaluate_all \\
    --active_modality_names tactile vision \\
    --tactile_model {tactile_model} \\
    --no_text_prompt \\
    --datasets {ds} --seed 42 \\
    {multi_pos_arg}{rct_eval_args}--datasets_dir {data_dir}

echo "  Touch-Language Acc"
python -m tools.visualize_affinity \\
    --checkpoint_path $CKPT \\
    --visualize_test --not_visualize --evaluate_all \\
    --active_modality_names tactile text \\
    --tactile_model {tactile_model} \\
    --no_text_prompt \\
    --datasets {ds} --seed 42 \\
    --similarity_thres {similarity_thres} \\
    {multi_pos_arg}{rct_eval_args}--datasets_dir {data_dir}
"""


def merge_defaults(defaults, exp):
    out = dict(defaults)
    out.update(exp)
    return out


def gen_script(exp_full):
    cfg = exp_full
    datasets_str = " ".join(cfg["datasets"])
    log_name = f"tvl_vitbase_{cfg['name']}"

    rct_train_args = ""
    if "rct" in cfg["datasets"]:
        rct_train_args = (
            f"--rct_train_csv {cfg['rct_train_csv']} \\\n    "
            f"--rct_test_csv {cfg['rct_test_csv']} \\\n    "
        )

    importance_sampling_args = ""
    if cfg.get("importance_sampling"):
        ratios = " ".join(str(r) for r in cfg["importance_sampling"])
        importance_sampling_args = f"--importance_sampling {ratios} \\\n    "

    parts = [SBATCH_HEADER.format(
        cpus=cfg["cpus"],
        mem_per_cpu=cfg["mem_per_cpu"],
        time=cfg["time"],
        job_name=cfg["name"],
        output_root=cfg["output_root"],
    )]
    parts.append(PROLOGUE.format(
        venv_path=cfg["venv_path"],
        output_root=cfg["output_root"],
        repo_dir=cfg["repo_dir"],
        data_dir=cfg["data_dir"],
    ))

    if cfg.get("skip_train", False):
        if not cfg.get("train_ckpt"):
            raise ValueError(f"experiment {cfg['name']}: skip_train but no train_ckpt set")
        parts.append(EVAL_CKPT_ONLY.format(train_ckpt=cfg["train_ckpt"]))
    else:
        parts.append(TRAIN_BLOCK.format(
            batch_size=cfg["batch_size"],
            epochs=cfg["epochs"],
            warmup_epochs=cfg["warmup_epochs"],
            datasets_str=datasets_str,
            log_name=log_name,
            cpus=cfg["cpus"],
            tactile_model=cfg["tactile_model"],
            blr=cfg["blr"],
            rct_train_args=rct_train_args,
            importance_sampling_args=importance_sampling_args,
            data_dir=cfg["data_dir"],
        ))

    parts.append(EVAL_HEADER)
    # --multi_positive_vision flag (default off, preserves strict-diagonal eval).
    # Set per-experiment via `multi_positive_vision: true` in yaml. Useful for
    # eval-only reruns against RCT ckpts where vision is per-material.
    multi_pos_arg = ""
    if cfg.get("multi_positive_vision"):
        multi_pos_arg = "--multi_positive_vision \\\n    "
    # For RCT eval, allow multiple csv variants to be evaluated per training run.
    # rct_eval_csvs (list) takes precedence over rct_test_csv (single).
    rct_eval_csvs = cfg.get("rct_eval_csvs") or [cfg["rct_test_csv"]]
    for ds in cfg["eval_on"]:
        if ds == "rct":
            for rct_csv in rct_eval_csvs:
                rct_eval_args = f"--rct_test_csv {rct_csv} \\\n    "
                parts.append("\n# RCT eval with caption variant: " + rct_csv + "\n")
                parts.append(EVAL_ONE_DATASET.format(
                    ds=ds,
                    tactile_model=cfg["tactile_model"],
                    similarity_thres=cfg["similarity_thres"],
                    rct_eval_args=rct_eval_args,
                    multi_pos_arg=multi_pos_arg,
                    data_dir=cfg["data_dir"],
                ))
        else:
            parts.append(EVAL_ONE_DATASET.format(
                ds=ds,
                tactile_model=cfg["tactile_model"],
                similarity_thres=cfg["similarity_thres"],
                rct_eval_args="",
                multi_pos_arg=multi_pos_arg,
                data_dir=cfg["data_dir"],
            ))

    # Combined-pool evals: each entry is a space-separated dataset list passed
    # as a single --datasets arg, producing one ConcatDataset candidate pool.
    # Used for D to reproduce README's 81.22% (SSVTP+HCT combined).
    for pool_str in cfg.get("eval_combined_pools") or []:
        rct_eval_args = ""
        if "rct" in pool_str.split():
            rct_eval_args = f"--rct_test_csv {cfg['rct_test_csv']} \\\n    "
        parts.append(f"\n# Combined-pool eval: --datasets {pool_str}\n")
        parts.append(EVAL_ONE_DATASET.format(
            ds=pool_str,
            tactile_model=cfg["tactile_model"],
            similarity_thres=cfg["similarity_thres"],
            rct_eval_args=rct_eval_args,
            multi_pos_arg=multi_pos_arg,
            data_dir=cfg["data_dir"],
        ))

    parts.append("\necho \"\"\necho \"DONE: {name}\"\n".format(name=cfg["name"]))
    return "".join(parts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(SCRIPT_DIR, "experiments.yaml"))
    p.add_argument("--out_dir", default=GENERATED_DIR)
    p.add_argument("--print-sbatch", action="store_true")
    args = p.parse_args()

    with open(args.config) as f:
        spec = yaml.safe_load(f)
    defaults = spec.get("defaults", {})
    experiments = spec.get("experiments", [])
    os.makedirs(args.out_dir, exist_ok=True)

    sbatch_cmds = []
    for exp in experiments:
        merged = merge_defaults(defaults, exp)
        out_path = os.path.join(args.out_dir, f"{merged['name']}.sh")
        with open(out_path, "w") as f:
            f.write(gen_script(merged))
        os.chmod(out_path, 0o755)
        print(f"wrote {out_path}")
        sbatch_cmds.append(f"sbatch {out_path}")

    if args.print_sbatch:
        print("\n# Submit with:")
        for c in sbatch_cmds:
            print(c)


if __name__ == "__main__":
    main()
