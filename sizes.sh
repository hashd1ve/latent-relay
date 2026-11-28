#!/bin/bash
# Phase F: run the depth meter for each new size as soon as its download is done.
cd "$(dirname "$0")"
for m in 0.6B 4B 14B; do
  until docker logs dl-qwen3b 2>&1 | grep -q "DONE Qwen/Qwen3-$m-Base"; do sleep 10; done
  ./run.sh depth MODELS=Qwen/Qwen3-$m-Base TAG=depth_$m > /dev/null 2>&1
  cp res/depth.log res/depth_$m.log
done
echo all done > res/sizes.done
