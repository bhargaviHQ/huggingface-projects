#!/usr/bin/env bash
# Merge a LoRA adapter into Qwen3.5-0.8B and export GGUF files for llama.cpp.
#
# Usage:
#   scripts/export_gguf.sh OUT_DIR [ADAPTER_REPO@REVISION] [QUANT ...]
#   scripts/export_gguf.sh ~/models/run2 bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2 Q8_0 Q4_K_M
#
# Without an adapter (pass "none"), the base model is exported the same way, as a control: it should
# score like the downloaded GGUF of the base model.
#
# Env vars:
#   LLAMA_CPP  llama.cpp checkout with llama-quantize built (default ~/llama.cpp);
#              cmake --build build --target llama-quantize
#
# Writes OUT_DIR/hf (merged model, about 3 GB, fp32), OUT_DIR/model-f16.gguf and one
# OUT_DIR/model-<QUANT>.gguf per quantization (default Q8_0). The adapter repo may be private:
# the Hugging Face token from `hf auth login` is used.
set -euo pipefail

out=${1:?usage: export_gguf.sh OUT_DIR [ADAPTER_REPO@REVISION|none] [QUANT ...]}
adapter=${2:-bhargavis/duckdb-text2sql-qwen3.5-0.8b-lora@run2}
shift $(( $# >= 2 ? 2 : $# ))
quants=("${@:-Q8_0}")
LLAMA_CPP=${LLAMA_CPP:-~/llama.cpp}
cd "$(dirname "$0")/.."
mkdir -p "$out"

uv run --with torch==2.11.0 --with transformers==5.23.0 --with peft==0.21.3 --with accelerate python - "$out/hf" "$adapter" <<'EOF'
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

out, adapter = sys.argv[1], sys.argv[2]
base_id = "Qwen/Qwen3.5-0.8B"
model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float32)  # text model only
if adapter != "none":
    from peft import PeftModel

    repo, _, rev = adapter.partition("@")
    model = PeftModel.from_pretrained(model, repo, revision=rev or None).merge_and_unload()
model.save_pretrained(out)
AutoTokenizer.from_pretrained(base_id).save_pretrained(out)
print(f"saved {type(model).__name__} to {out}")
EOF

# the converter only needs transformers for the tokenizer, so it is not pinned here
PYTHONPATH="$LLAMA_CPP/gguf-py" uv run --no-project --with torch==2.11.0 --with transformers --with numpy \
  --with sentencepiece --with safetensors --with protobuf \
  python "$LLAMA_CPP/convert_hf_to_gguf.py" "$out/hf" --outtype f16 --outfile "$out/model-f16.gguf" \
  --model-name "Qwen3.5-0.8B duckdb-text2sql ${adapter##*@}"
for q in "${quants[@]}"; do
  "$LLAMA_CPP/build/bin/llama-quantize" "$out/model-f16.gguf" "$out/model-$q.gguf" "$q" > /dev/null
  echo "wrote $out/model-$q.gguf"
done
