#!/bin/bash
# Downloads the private brains with the Space's HF_TOKEN secret, starts one llama.cpp server for each,
# then the front door on the Space's port.
set -e
hf download "${GGUF_REPO:-Chawtin01/Opal-GGUF}" --include "*.gguf" --local-dir brains
port=8081
: > brains.txt
for f in brains/*.gguf; do
  name=$(basename "$f" .gguf)
  /app/llama-server -m "$f" --alias "$name" --host 127.0.0.1 --port $port -c 8192 -t 2 --jinja \
    --reasoning-budget 0 --no-webui &
  echo "$name $port" >> brains.txt
  port=$((port + 1))
done
exec python3 door.py
