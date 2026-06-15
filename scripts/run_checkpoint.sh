#!/bin/bash
# ============================================================================
# 使用 vLLM 加载 LoRA checkpoint 并启动 OpenAI-compatible API server
#
# Usage:
#   bash scripts/run_checkpoint.sh /path/to/checkpoint
#   bash scripts/run_checkpoint.sh /path/to/checkpoint --port 8001 --npu 4,5
#   bash scripts/run_checkpoint.sh --full /path/to/merged_model  # 非 LoRA
#
# 启动后，可用 Streamlit 测试界面连接：
#   streamlit run scripts/test_agent_run.py
# ============================================================================
set -e

CHECKPOINT_DIR=""
BASE_MODEL="${BASE_MODEL:-/data/models/Qwen/Qwen3.5-4B}"
PORT=8000
NPU_IDS="0"
FULL_MODEL=false
MAX_LORA_RANK=64
MAX_MODEL_LEN=20480

while [[ $# -gt 0 ]]; do
    case $1 in
        --base-model) BASE_MODEL="$2"; shift 2;;
        --port)       PORT="$2";       shift 2;;
        --npu)        NPU_IDS="$2";    shift 2;;
        --full)       FULL_MODEL=true; shift;;
        --max-lora-rank) MAX_LORA_RANK="$2"; shift 2;;
        --max-model-len) MAX_MODEL_LEN="$2"; shift 2;;
        -h|--help)
            echo "Usage: bash scripts/run_checkpoint.sh [OPTIONS] CHECKPOINT_DIR"
            echo ""
            echo "Options:"
            echo "  --base-model MODEL   基础模型路径 (默认: /data/models/Qwen/Qwen3.5-4B)"
            echo "  --port PORT          服务端口 (默认: 8000)"
            echo "  --npu NPU_IDS        NPU ID，逗号分隔 (默认: 0)"
            echo "  --full               CHECKPOINT_DIR 为完整模型，非 LoRA"
            echo "  --max-lora-rank N    LoRA 最大 rank (默认: 64)"
            echo "  --max-model-len N    最大序列长度 (默认: 20480)"
            exit 0;;
        *) CHECKPOINT_DIR="$1"; shift;;
    esac
done

if [[ -z "$CHECKPOINT_DIR" ]]; then
    echo "Error: 请指定 checkpoint 目录"
    echo "Usage: bash scripts/run_checkpoint.sh /path/to/checkpoint"
    exit 1
fi

# 确认路径存在
if [[ ! -d "$CHECKPOINT_DIR" ]]; then
    echo "Error: 目录不存在: $CHECKPOINT_DIR"
    exit 1
fi

export ASCEND_RT_VISIBLE_DEVICES=$NPU_IDS
export CUDA_VISIBLE_DEVICES=$NPU_IDS

echo "============================================"
echo " vLLM Checkpoint Server"
echo "============================================"
echo "  Base model:  $BASE_MODEL"
echo "  Checkpoint:  $CHECKPOINT_DIR"
echo "  Mode:        $(if $FULL_MODEL; then echo 'Full model'; else echo 'LoRA adapter'; fi)"
echo "  Port:        $PORT"
echo "  NPUs:        $NPU_IDS"
echo "  Max len:     $MAX_MODEL_LEN"
echo "============================================"

if $FULL_MODEL; then
    # 完整模型：直接加载 checkpoint 目录
    vllm serve "$CHECKPOINT_DIR" \
        --port "$PORT" \
        --trust-remote-code \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization 0.85
else
    # LoRA adapter：基础模型 + LoRA 模块
    vllm serve "$BASE_MODEL" \
        --enable-lora \
        --lora-modules "checkpoint=$CHECKPOINT_DIR" \
        --max-lora-rank "$MAX_LORA_RANK" \
        --port "$PORT" \
        --trust-remote-code \
        --max-model-len "$MAX_MODEL_LEN" \
        --gpu-memory-utilization 0.85
fi
