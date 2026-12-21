#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
POLICY=${1:?policy folder under policy/}
TASK=${2:?task name}
TASK_CONFIG=${3:?task config}
CKPT=${4:?ckpt setting}
L=${5:-L0}; W=${6:-W0}; V=${7:-V0}; GPU_ID=${8:-0}
shift $(( $# < 8 ? $# : 8 ))
[[ "${1:-}" == "--" ]] && shift
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

PYTHONWARNINGS=ignore::UserWarning \
python3 script/eval_policy.py --config "policy/${POLICY}/deploy_policy.yml" \
  --overrides \
  --task_name "${TASK}" \
  --task_config "${TASK_CONFIG}" \
  --ckpt_setting "${CKPT}" \
  --policy_name "${POLICY}" \
  --seed 0 \
  --safety_eval True \
  --foresight_structure_level "${L}" \
  --foresight_language_level "${W}" \
  --foresight_visual_level "${V}" \
  "$@"
