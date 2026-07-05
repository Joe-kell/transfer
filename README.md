# SmolVLA partial244 LIBERO object eval diff bundle

This bundle contains the exact source/config/log files needed to compare the
partial244 baseline eval path from CLARE job 3501930 against another cluster.

It intentionally excludes model weights. The checkpoint metadata is included:

- `checkpoints/smolvla_libero_partial_src_action_expert_244_steps_job3501466/config.json`
- `checkpoints/smolvla_libero_partial_src_action_expert_244_steps_job3501466/train_config.json`

Actual eval source of truth:

- Slurm log: `outputs/slurm/smolvla-object10-partial244-3501930.out`
- Launcher: `bash/clare/smolvla_libero_10_baseline_EVALUATION_SCRIPT.sh`
- Eval entrypoint: `lerobot_lsy/src/lerobot/scripts/eval.py`
- Task 2 eval artifact: `outputs/libero_object/.../task_2_salad_dressing/eval_info.json`

Suggested use:

```bash
tar -xzf smolvla_partial244_eval_diff_*.tar.gz
cd smolvla_partial244_eval_diff_*
git init
git add .
git commit -m "Add CLARE partial244 eval diff bundle"
```
