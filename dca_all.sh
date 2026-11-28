#!/bin/bash
cd "$(dirname "$0")"
for m in 14B 8B 4B; do
  ./run.sh dca MODELS=Qwen/Qwen3-$m-Base > /dev/null 2>&1
  cp res/dca.log res/dca_$m.log
done
echo done > res/dca.done
