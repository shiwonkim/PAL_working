#!/usr/bin/env bash
# Qwen2.5-0.5B (Stage 1 텍스트 인코더). HF_HUB_DISABLE_XET=1 은 이 서버 필수.
set -uo pipefail
export HF_HUB_DISABLE_XET=1
source ~/miniconda3/etc/profile.d/conda.sh
conda activate pal_audio
python - <<'PY'
from huggingface_hub import snapshot_download
from transformers import AutoConfig
p = snapshot_download("Qwen/Qwen2.5-0.5B",
                      allow_patterns=["*.json","*.safetensors","*.txt","*.model","tokenizer*"],
                      max_workers=4)
print("snapshot:", p)
c = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B")
print(f"hidden_size={c.hidden_size}  layers={c.num_hidden_layers}  "
      f"heads={c.num_attention_heads}  vocab={c.vocab_size}  max_pos={c.max_position_embeddings}")
print(f"-> hidden_states 개수 = 1 + {c.num_hidden_layers} = {1+c.num_hidden_layers}  "
      f"(config layer_txt=23 유효범위 0..{c.num_hidden_layers})")
PY
echo "QWEN_DL_DONE rc=$?"
