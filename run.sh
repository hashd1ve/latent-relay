#!/bin/bash
# usage: ./run.sh PHASE [ENV=VAL ...]   runs relay.py PHASE in a container (IMAGE, default iw-dl:1: any image
# with torch 2.13 and transformers 5.19), log in res/PHASE.log
cd "$(dirname "$0")"; mkdir -p res
phase=$1; shift
envs=(); for kv in "$@"; do envs+=(-e "$kv"); done
docker run --rm --name relay-$phase --gpus all --ipc=host -e HF_HUB_OFFLINE=1 -e PYTHONUNBUFFERED=1 "${envs[@]}" \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface -v "$PWD":/w -w /w --entrypoint python "${IMAGE:-iw-dl:1}" relay.py $phase \
  2>&1 | grep -v "_pytree.py\|register_constant" | tee res/$phase.log
