# Sourced by the phase launchers with here, gpu, run_dir and module set.
base=${ISAAC_RUNTIME_ROOT:-/mnt/hwdata/wangsen}
root=${ROBODOJO_ROOT:-$base/simulators/RoboDojo}
venv="$base/codex/envs/state-forking-isaac51-p0b"
kit="$venv/lib/python3.11/site-packages/isaacsim"
deps="$base/RUA/astra_vault/cache/isaac_py_deps"
packages="$base/codex/packages/state-forking-rl"
sysroot="$packages/syslibs-ubuntu24-p0b"
overlay="$packages/task-python-overlay-p0b"
vulkan=/usr/share/vulkan/icd.d/nvidia_icd.json
egl=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
cache="${TMPDIR:-/tmp}/anchor-rua-$(id -u)"
mkdir -p "$cache"/{home,tmp,cache,documents,logs,profile}

mounts=()
for src in "$root" "$base/codex/python/cpython-3.11.13-linux-x86_64-gnu" "$venv" \
           "$deps" "$sysroot" "$overlay" "$overlay-v2" "$vulkan" "$egl"; do
    [[ -e "$src" ]] || { echo "Missing dependency: $src" >&2; exit 1; }
    mounts+=(--mount "type=bind,source=$src,target=$src,readonly")
done
# Kit's interactive prompt writes EULA_ACCEPTED inside the shared installation.
# Ask the operator here instead and forward consent for this process only.
if [[ ${OMNI_KIT_ACCEPT_EULA:-} != YES ]]; then
    echo 'NVIDIA Omniverse License Agreement https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html'
    if [[ ! -t 0 ]] || ! read -r -p 'Do you accept the agreement for this run? (Yes/No) ' reply || [[ $reply != Yes ]]; then
        echo 'No license acceptance provided. Skipping launch.' >&2
        exit 2
    fi
    export OMNI_KIT_ACCEPT_EULA=YES
fi
launch=(--rm)
if [[ "$module" == anchor_rua.tests.test_03_part_memory || "$module" == anchor_rua.tests.test_04a_evolve_and_runtime ]]; then
    launch=(-d --name "$name" --init)
    if [[ -n ${worker_seed:-} ]]; then
        mode=,readonly
        if [[ "$worker_seed" == 0 && "$module" == anchor_rua.tests.test_03_part_memory ]]; then mode=; fi
        mounts+=(--mount "type=bind,source=$bank,target=/memory_store$mode" --env "CUDA_VISIBLE_DEVICES=$gpu_uuid")
    fi
    mounts+=(--mount "type=bind,source=$socket_dir,target=/socket,readonly" --env ANCHOR_SOCKET=/socket/vision.sock)
fi
docker run "${launch[@]}" --pull=never --network none --shm-size=8g \
    --user "$(id -u):$(id -g)" --gpus "device=$gpu" \
    "${mounts[@]}" --mount "type=bind,source=$here,target=/code/anchor_rua,readonly" \
    --mount "type=bind,source=$run_dir,target=/output" \
    --mount "type=bind,source=$cache,target=/runtime" \
    --mount "type=bind,source=$cache/cache,target=$kit/kit/cache" \
    --mount "type=bind,source=$cache/documents,target=$kit/kit/data/documents" \
    --mount "type=bind,source=$cache/logs,target=$kit/kit/logs" \
    --mount "type=bind,source=$cache/profile,target=/.nvidia-omniverse" \
    --workdir /runtime/tmp --env HOME=/runtime/home --env TMPDIR=/runtime/tmp \
    --env OMNI_KIT_ACCEPT_EULA --env ACCEPT_EULA --env OMP_NUM_THREADS=2 --env MKL_NUM_THREADS=2 \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    --env VK_ICD_FILENAMES="$vulkan" --env VK_DRIVER_FILES="$vulkan" \
    --env __EGL_VENDOR_LIBRARY_FILENAMES="$egl" --env ROBODOJO_ROOT="$root" \
    --env ROBODOJO_SDK_EXPERIENCE="$kit/apps/isaacsim.exp.base.python.kit" \
    --env SETUPTOOLS_SCM_PRETEND_VERSION=0.0.0+gd17b54ce32cb \
    --env PYTHONPATH="/code:$deps:$overlay-v2:$overlay" \
    --env LD_LIBRARY_PATH="$sysroot/usr/lib/x86_64-linux-gnu:$sysroot/lib/x86_64-linux-gnu:/usr/local/nvidia/lib:/usr/local/nvidia/lib64" \
    nvidia/cuda:12.8.0-base-ubuntu24.04 \
    "$venv/bin/python" -B -s -u -m "$module" --out /output "$@"
