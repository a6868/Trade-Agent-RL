#!/bin/bash
# ============================================================================
# Trade Agent MVP — GRPO 训练启动脚本
#
# 模型: Qwen3.5-4B (VLM，冻结视觉头，仅训练 LLM)
# 算法: GRPO (无 critic)
#
# Usage:
#   bash run_grpo-qwen35.sh
#   bash run_grpo-qwen35.sh trainer.total_epochs=3
# ============================================================================
set -x

# ========================= NPU 配置 =========================
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V1=1
export VLLM_ATTENTION_BACKEND=XFORMERS
# export ASCEND_LAUNCH_BLOCKING=1

# ========================= 路径配置 =========================
DATA_DIR=${DATA_DIR:-./data}
MODEL_PATH=${MODEL_PATH:-./models/Qwen3.5-4B}

# 数据集（gen_rl_dataset.py 生成的 JSONL）
train_files="['$DATA_DIR/rl_train.json']"
val_files="['$DATA_DIR/rl_val.json']"

# 工具配置
tool_config_path=tool_config.yaml

# reward 函数
reward_fn_path=reward_fn.py
reward_fn_name=compute_score

# checkpoint 输出
project_name=trade-agent
experiment_name=Qwen3.5-4B_grpo-$(date +%Y%m%d-%H%M%S)
default_local_dir=$DATA_DIR/checkpoints/$experiment_name

# ========================= 硬件 & 性能 =========================
max_prompt_length=8192
max_response_length=10240
actor_max_token_len_per_gpu=$(( (max_prompt_length + max_response_length) * 2 ))
log_prob_max_token_len_per_gpu=$(( actor_max_token_len_per_gpu * 2 ))

# ========================= 启动训练 =========================
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=True \
  algorithm.kl_ctrl.kl_coef=0.03 \
  \
  data.train_files="$train_files" \
  data.val_files="$val_files" \
  data.return_raw_chat=True \
  data.train_batch_size=8 \
  data.max_prompt_length=$max_prompt_length \
  data.max_response_length=$max_response_length \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  +data.apply_chat_template_kwargs.enable_thinking=True \
  \
  custom_reward_function.path=$reward_fn_path \
  custom_reward_function.name=$reward_fn_name \
  \
  actor_rollout_ref.model.path=$MODEL_PATH \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.kl_loss_coef=0.0 \
  actor_rollout_ref.actor.clip_ratio_low=0.2 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.clip_ratio_c=10.0 \
  actor_rollout_ref.actor.optim.lr=3e-6 \
  actor_rollout_ref.actor.optim.lr_scheduler_type=cosine \
  actor_rollout_ref.actor.optim.min_lr_ratio=0.1 \
  actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
  actor_rollout_ref.actor.entropy_coeff=0.001 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$actor_max_token_len_per_gpu \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  +actor_rollout_ref.model.override_config.attn_implementation=eager \
  actor_rollout_ref.actor.use_torch_compile=False \
  \
  actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=$log_prob_max_token_len_per_gpu \
  \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.n=16 \
  actor_rollout_ref.rollout.top_p=0.95 \
  actor_rollout_ref.rollout.top_k=20 \
  actor_rollout_ref.rollout.temperature=1.2 \
  actor_rollout_ref.rollout.val_kwargs.n=8 \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=4096 \
  \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.tool_config_path=$tool_config_path \
  actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
  actor_rollout_ref.rollout.multi_turn.max_parallel_calls=3 \
  actor_rollout_ref.rollout.multi_turn.max_user_turns=10 \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=10 \
  actor_rollout_ref.rollout.multi_turn.max_tool_response_length=2048 \
  \
  actor_rollout_ref.rollout.agent.agent_loop_config_path=agent_loop_config.yaml \
  actor_rollout_ref.rollout.agent.default_agent_loop=trader_agent \
  \
  actor_rollout_ref.nccl_timeout=1800 \
  \
  trainer.logger="['console','swanlab']" \
  trainer.project_name=$project_name \
  trainer.experiment_name=$experiment_name \
  trainer.n_gpus_per_node=8 \
  trainer.nnodes=1 \
  trainer.val_before_train=True \
  trainer.save_freq=3 \
  trainer.test_freq=3 \
  trainer.total_epochs=3 \
  trainer.default_local_dir=$default_local_dir \
  "$@"
