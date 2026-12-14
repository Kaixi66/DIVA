#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/oft"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
runs="${RUNS:-$PWD/runs}"
base="${OFT_CHECKPOINT:-$runs/oft--150000_chkpt}"
case "${1:-}" in
  eval)
    checkpoint="${DIVA_CHECKPOINT:-$runs/diva--10000_chkpt}"
    for suite in libero_spatial libero_object libero_goal libero_10; do
      python experiments/robot/libero/run_libero_eval.py --pretrained_checkpoint "$checkpoint" --task_suite_name "$suite"
    done
    exit 0 ;;
  oft)
    args=(--vla_path "${VLA_PATH:-openvla/openvla-7b}" --max_steps 150000 --save_freq 50000 --use_text_token_gate False) ;;
  diva)
    args=(--vla_path "$base" --init_step 150000 --max_steps 10000 --save_freq 10000
      --lr_scheduler_type cosine --lr_warmup_steps 1000 --cosine_min_lr_ratio 0.1 --max_grad_norm 1.0
      --use_text_token_gate True --text_token_gate_text_pooling_mode contrastive_alignment_score
      --text_token_gate_pool_instruction_only True --text_token_gate_filter_stopwords True
      --contrastive_visual_tau 0.10 --contrastive_text_tau 0.05
      --gazing_mode self_attention --self_attn_dim 512 --self_attn_heads 8 --self_attn_layers 1
      --layer_gate_mode threshold --layer_gate_threshold 0.3 --layer_gate_strength 0.5
      --text_token_gate_budget 0.4 --text_token_gate_budget_loss_weight 0.01) ;;
  *) echo "Usage: bash run.sh {oft|diva|eval}" >&2; exit 2 ;;
esac
torchrun --standalone --nnodes 1 --nproc-per-node "${GPUS:-8}" vla-scripts/finetune.py \
  --dataset_name libero_4_task_suites_no_noops --data_root_dir "${DATA_ROOT:?Set DATA_ROOT to the RLDS directory}" \
  --run_root_dir "$runs" --run_id_override "$1" --wandb_project DIVA \
  --num_images_in_input 2 --use_proprio True --image_aug True --use_l1_regression True \
  --lora_rank 32 --learning_rate 0.0005 --batch_size "${BATCH:-8}" --grad_accumulation_steps "${ACCUM:-1}" \
  "${args[@]}"
