#!/usr/bin/env bash
#SBATCH --job-name=smolvla_object10_partial125_eval
#SBATCH --output=/home/s2758621/CLARE/clare/outputs/slurm/smolvla-object10-partial125-%j.out
#SBATCH --error=/home/s2758621/CLARE/clare/outputs/slurm/smolvla-object10-partial125-%j.err
#SBATCH --partition=ICF-Free
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=20
#SBATCH --mem=200G
#SBATCH --gres=gpu:a40:1

set -Eeuo pipefail
ulimit -c unlimited || true

REPO_ROOT=${REPO_ROOT:-/home/s2758621/CLARE/clare}
CONDA_BASE=${CONDA_BASE:-/home/s2758621/miniconda3}
CLARE_CONDA_ENV=${CLARE_CONDA_ENV:-clare_smolvla}

source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CLARE_CONDA_ENV}"

cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}/gym-libero:${REPO_ROOT}/lerobot_lsy/src:${REPO_ROOT}/peft_lsy/src:${PYTHONPATH:-}"
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${REPO_ROOT}/data/lerobot}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}
export MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-0}
export PYTHONFAULTHANDLER=${PYTHONFAULTHANDLER:-1}
export TORCH_SHOW_CPP_STACKTRACES=${TORCH_SHOW_CPP_STACKTRACES:-1}

SEED=${1:-42}
POLICY_TYPE=${POLICY_TYPE:-smolvla}
PRETRAIN_PATH=${PRETRAIN_PATH:-./checkpoints/smolvla_libero_partial_src_action_expert_125_steps_job7395}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-smolvla_partial125_job7395_libero_object_baseline}
NUM_TASKS=${NUM_TASKS:-10}
LIBERO_BENCHMARK=${LIBERO_BENCHMARK:-libero_object}
DATASET_SUITE=${DATASET_SUITE:-libero_object}
LIBERO_TASK_PREFIX=${LIBERO_TASK_PREFIX:-Libero_Object_Task}
DATASET_ROOT=${DATASET_ROOT:-continuallearning}

SBATCH_GPU_GRES=${SBATCH_GPU_GRES:-gpu:a40:1}
SBATCH_GPU_TYPE=${SBATCH_GPU_GRES#gpu:}
SBATCH_GPU_TYPE=${SBATCH_GPU_TYPE%%:*}
GPU_NAME=${GPU_NAME:-${SBATCH_GPU_TYPE}}
RUN_DATE=${RUN_DATE:-$(date +%F)}
RUN_TIME=${RUN_TIME:-$(date +%H-%M-%S)}
RUN_JOB_ID=${SLURM_JOB_ID:-nojob}
RUN_ID=${RUN_ID:-run_${RUN_DATE}_${RUN_TIME}_job${RUN_JOB_ID}_gpu-${GPU_NAME}}
RUN_OUTPUT_DIR=${RUN_OUTPUT_DIR:-./outputs/${LIBERO_BENCHMARK}/baseline/${EXPERIMENT_NAME}/seed_${SEED}/${RUN_ID}}

EVAL_ENV_BATCH_SIZE=${EVAL_ENV_BATCH_SIZE:-4}
N_EVAL=${N_EVAL:-20}
N_EVAL_BATCHES=${N_EVAL_BATCHES:-$(((N_EVAL + EVAL_ENV_BATCH_SIZE - 1) / EVAL_ENV_BATCH_SIZE))}
EVAL_USE_ASYNC_ENVS=${EVAL_USE_ASYNC_ENVS:-false}
EVAL_MAX_EPISODES_RENDERED=${EVAL_MAX_EPISODES_RENDERED:-4}

if (( NUM_TASKS < 1 || NUM_TASKS > 10 )); then
    echo "NUM_TASKS must be between 1 and 10, got ${NUM_TASKS}." >&2
    exit 2
fi

echo "CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV:-}"
echo "PYTHON=$(command -v python)"
python --version
echo "REPO_ROOT=${REPO_ROOT}"
echo "HF_LEROBOT_HOME=${HF_LEROBOT_HOME}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "MUJOCO_GL=${MUJOCO_GL}"
echo "PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-}"
echo "MUJOCO_EGL_DEVICE_ID=${MUJOCO_EGL_DEVICE_ID:-}"
echo "POLICY_TYPE=${POLICY_TYPE}"
echo "PRETRAIN_PATH=${PRETRAIN_PATH}"
echo "RUN_OUTPUT_DIR=${RUN_OUTPUT_DIR}"
echo "NUM_TASKS=${NUM_TASKS}"
echo "LIBERO_BENCHMARK=${LIBERO_BENCHMARK}"
echo "DATASET_SUITE=${DATASET_SUITE}"
echo "LIBERO_TASK_PREFIX=${LIBERO_TASK_PREFIX}"
echo "EVAL_ENV_BATCH_SIZE=${EVAL_ENV_BATCH_SIZE}"
echo "N_EVAL_BATCHES=${N_EVAL_BATCHES}"
echo "N_EVAL=${N_EVAL}"
echo "EVAL_USE_ASYNC_ENVS=${EVAL_USE_ASYNC_ENVS}"
echo "EVAL_MAX_EPISODES_RENDERED=${EVAL_MAX_EPISODES_RENDERED}"

python - <<'PY'
import os
import sys
import torch

print(f"CUDA_PREFLIGHT CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
try:
    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    print(f"CUDA_PREFLIGHT available={available} count={count}", flush=True)
    if not available or count < 1:
        raise RuntimeError("torch.cuda is not available")
    print(f"CUDA_PREFLIGHT device0={torch.cuda.get_device_name(0)}", flush=True)
    torch.ones(1, device="cuda:0").cpu()
except Exception as exc:
    print(f"CUDA_PREFLIGHT_FAILED: {exc}", file=sys.stderr, flush=True)
    sys.exit(3)
PY

if [[ ! -d "${PRETRAIN_PATH}" ]]; then
    echo "Missing PRETRAIN_PATH: ${PRETRAIN_PATH}" >&2
    echo "Set PRETRAIN_PATH to the local SmolVLA checkpoint before submitting." >&2
    exit 2
fi

run_baseline_task() {
    local task_id=$1

    python ./lerobot_lsy/src/lerobot/scripts/eval.py \
        --seed="${SEED}" \
        --job_name="${POLICY_TYPE}_baseline_seed_${SEED}_${LIBERO_BENCHMARK}_task_${task_id}" \
        --output_dir="${RUN_OUTPUT_DIR}/task_${task_id}" \
        --dataset.repo_id="${DATASET_ROOT}/${DATASET_SUITE}_image_task_${task_id}" \
        --policy.path="${PRETRAIN_PATH}" \
        --policy.push_to_hub=false \
        --policy.device=cuda \
        --env.type=libero \
        --env.benchmark="${LIBERO_BENCHMARK}" \
        --env.task="${LIBERO_TASK_PREFIX}_${task_id}" \
        --eval.batch_size="${EVAL_ENV_BATCH_SIZE}" \
        --eval.n_episodes="${N_EVAL}" \
        --eval.use_async_envs="${EVAL_USE_ASYNC_ENVS}" \
        --eval.max_episodes_rendered="${EVAL_MAX_EPISODES_RENDERED}"
}

for ((TASK_ID = 0; TASK_ID < NUM_TASKS; TASK_ID++)); do
    run_baseline_task "${TASK_ID}"
done
