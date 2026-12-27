#!/usr/bin/env bash
# GPU job: translate one model's planned segments of the translation benchmark for about 50 minutes.
# Usage: MODEL=<model folder, e.g. qwen3.8-27b> benchmark_translate_job.sh
# The LLMs run from the vllm image (vLLM 0.33.0), on a GPU with bfloat16 and the model's memory_gb
# (translation_benchmark/assets/models.csv). NLLB runs from the jobs image, converted to CTranslate2 first,
# exactly as the corpus's translation runs it (convert_model.sh). A job given several GPUs (-l gpu=2) splits
# the model over them, for a model larger than one GPU.
set -euo pipefail
MODEL="${MODEL:?set MODEL}"
[ "$MODEL" = nllb-200-3.3b ] || IMAGE_FLAVOUR=vllm
source "$(dirname "$0")/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nllb=()
if [ "$MODEL" = nllb-200-3.3b ]; then
  in_image ct2-transformers-converter \
    --model facebook/nllb-200-3.3B --revision 1a07f7d195896b2114afcb79b7b57ab512e7b43e \
    --output_dir "$WORK/nllb" --quantization float16 \
    --copy_files tokenizer.json sentencepiece.bpe.model special_tokens_map.json tokenizer_config.json
  nllb=(--nllb "$WORK/nllb")
fi
pampa-corpus benchmark-translate --model "$MODEL" "${nllb[@]}" \
  --work "$WORK/scratch" --offset "${OAR_JOB_ID:-0}" --budget-minutes "${MINUTES:-50}"
