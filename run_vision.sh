#!/usr/bin/env bash
set -euo pipefail
gpu=${1:-4}
[[ "$gpu" =~ ^[0-9]+$ && "$gpu" != 5 ]] || exit 2
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
work=${ANCHOR_SOCKET_DIR:-/tmp/anchor-rua-vision-$(id -u)}
mkdir -p -m 700 "$work"
[[ -O "$work" && ! -L "$work" && $(stat -c '%a' "$work") == 700 ]] || {
    echo "Expected a private socket directory" >&2; exit 2;
}
env_dir=${VISION_ENV:-/mnt/hwdata/cfy/miniconda3/envs/vllm}
DINO_PATH=${DINO_PATH:-/mnt/hwdata/wangsen/DINO/dinov3-vitb16-pretrain-lvd1689m}
SAM_PATH=${SAM_PATH:-/mnt/hwdata/wangsen/RUA/models/sam3}
GROUNDING_PATH=${GROUNDING_PATH:-/mnt/hwdata/cfy/tmp/anchor-vision-models/grounding-dino-tiny}
LOCAL_VLM_PATH=${LOCAL_VLM_PATH:-/mnt/hwdata/cfy/agent/models/Qwen3.5-4B}
mounts=()
for key in DINO_PATH SAM_PATH GROUNDING_PATH LOCAL_VLM_PATH;do
    mounts+=(--mount "type=bind,source=${!key},target=/models/$key,readonly" --env "$key=/models/$key")
done
name=anchor-vision-$(id -u)
if [[ "$(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || true)" == running ]]; then
    echo "Already running: $name"
    exit
fi
if [[ "$(docker inspect -f '{{.State.Status}}' "$name" 2>/dev/null || true)" == exited ]]; then
    docker rm "$name"
fi
docker run -d --name "$name" --pull=never --network none --user "$(id -u):$(id -g)" \
  --gpus "device=$gpu" --shm-size=4g --env VISION_FRACTION=0.30 --env OMP_NUM_THREADS=3 --env MKL_NUM_THREADS=3 \
  --env HOME=/tmp --env USER=anchor --env HF_HUB_OFFLINE=1 --env PYTHONPATH=/code --env PYTHONUNBUFFERED=1 \
  --mount "type=bind,source=$env_dir,target=/venv,readonly" \
  --mount "type=bind,source=$here,target=/code/anchor_rua,readonly" \
  --mount "type=bind,source=$work,target=/socket" "${mounts[@]}" \
  nvidia/cuda:12.8.0-base-ubuntu24.04 /venv/bin/python -s -B -m anchor_rua.services.vision_server --socket /socket/vision.sock
