# Experiments

Every training/eval run in the paper is declared in
[`experiments.yaml`](experiments.yaml) and rendered into a SLURM script by
[`gen_experiments.py`](gen_experiments.py). [`examples/`](examples/) holds one
representative rendered script per run type — paths, partitions, and module
loads are cluster-specific placeholders (`/path/to/workspace`), so adapt them
or regenerate the full set from the YAML.

All training runs use ViT-Base (`vit_base_patch16_224`), batch size 256,
200 epochs, warmup 10, base lr 1.5e-4, weight decay 0.05, on 1 GPU.
RCT eval test = material-holdout K=20, `union(wang, shuo)` annotation.

## Cross-domain transfer matrix

7 runs covering all subsets of {SSVTP, HCT, RCT(union)} as training source.

| Run | Train datasets | RCT train csv | Importance sampling | Notes |
|---|---|---|---|---|
| `D_tvl_baseline_eval` | — (eval only) | — | — | Released-TVL-checkpoint eval; includes combined-pool SSVTP+HCT eval for parity with the TVL README number. |
| `A_ssvtp_only` | ssvtp | — | — | Single-source SSVTP. |
| `B_hct_only` | hct | — | — | Single-source HCT. |
| `C_rct_only_union` | rct | `train_matholdout_K20_union.csv` | — | Single-source RCT. |
| `AC_ssvtp_plus_rct_union` | ssvtp, rct | `train_matholdout_K20_union.csv` | `[1.0, 0.18]` | Drop-HCT ablation. |
| `BC_hct_plus_rct_union` | hct, rct | `train_matholdout_K20_union.csv` | `[0.5, 0.5]` | Drop-SSVTP ablation. |
| `E_tvl_plus_rct_union` | ssvtp, hct, rct | `train_matholdout_K20_union.csv` | `[0.4, 0.4, 0.2]` | Full multi-source. |

All runs evaluate on ssvtp, hct, and rct (`test_matholdout_K20_union.csv`).

## Depth-filtered variants

The 4 RCT-using runs above repeated with `train_matholdout_K20_union_deep5.csv`
(5 deepest frames per `(material, sensor, position)` trajectory); each evaluates
against both the original and the deep5 test csvs for paired comparison:
`C_rct_only_deep5`, `AC_ssvtp_plus_rct_deep5` (`[1.0, 0.57]`),
`BC_hct_plus_rct_deep5` (`[0.5, 1.0]`), `E_tvl_plus_rct_deep5` (`[0.4, 0.4, 0.2]`).

Further variants (held-out position, random-1% low-data, caption sources) are
declared in `experiments.yaml`; see `examples/` for one rendered script of each type.

## Analysis pairings

| Question | Compare |
|---|---|
| TVL baseline reproduces? | D combined-pool SSVTP+HCT eval vs the TVL README number |
| Negative transfer (add RCT to TVL)? | D vs E_union on SSVTP, HCT |
| Negative transfer mitigated by depth filter? | E_union vs E_deep5 on SSVTP, HCT |
| Multi-source helps RCT? | C_union vs E_union on RCT |
| Single-source generalization? | A vs B vs C, off-diagonal cells |
| Drop-one ablation: do we need HCT? SSVTP? | AC vs E (no HCT), BC vs E (no SSVTP) |
| Does cleaner RCT train help cross-domain? | C_union vs C_deep5 on SSVTP, HCT |
| Meaningful self-retrieval on cleaner test? | each `_deep5` run on RCT(orig) vs RCT(deep5) |

## Adding or modifying runs

1. Edit `experiments.yaml` — add an entry under `experiments:` (any default
   field can be overridden per experiment).
2. Run `python gen_experiments.py` to render `generated/*.sh`.
3. Submit with `sbatch generated/<name>.sh`.

### The `--multi_positive_vision` flag

RCT shares one photograph per material, so many tactile frames map to an
identical vision embedding and strict-diagonal tactile→vision retrieval is
ill-defined. `--multi_positive_vision` treats samples sharing a vision
embedding as positives. SSVTP/HCT numbers are unaffected (per-frame vision
degenerates to the diagonal); RCT tactile→vision becomes meaningful.

## Output convention

Each script writes to `outputs/<job-name>-<jobid>/`:

- `<log_name>/checkpoint-acc1.pth` — best-val checkpoint (`-acc5`, plain
  `checkpoint.pth` = last epoch)
- `<log_name>/log.txt` — per-epoch summary; tensorboard events alongside

SLURM stdout goes to `outputs/slurm-<jobid>.out`; grep `tac_vis_acc1` /
`tac_txt_acc1` to extract per-dataset eval numbers (`tools/results/parse_eval_logs.py`
does this in bulk).
