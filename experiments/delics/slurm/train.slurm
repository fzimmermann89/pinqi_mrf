#!/bin/bash
#SBATCH --job-name=pinqi-delics
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:H100:1
#SBATCH --partition=equipment_typeG
#SBATCH --time=4-00:00:00
#SBATCH --no-requeue
set -euo pipefail

root="$SLURM_SUBMIT_DIR"
cd "$root"
experiment="$root/experiments/delics"
fold=${1:?Pass a fold name such as case000}
shift
test -r "$experiment/folds/$fold.yaml"
: "${DELICS_CACHE:?Set DELICS_CACHE to the prepared folder containing radial and frames}"
: "${DELICS_DICTIONARY:?Set DELICS_DICTIONARY to the two-dummy-train MAT file}"
test -r "$DELICS_DICTIONARY"
python=${PINQI_PYTHON:-"$root/.venv/bin/python"}
run_name="delics-$fold-$SLURM_JOB_ID"
revision=$(git rev-parse HEAD)
if [[ "$revision" != "${PINQI_REVISION:-$revision}" ]] ||
    ! git diff --quiet "$revision" -- src experiments configs ||
    [[ -n $(git ls-files --others -- 'experiments/delics/folds/case*.yaml') ]]; then
    echo 'PINQI sources or configs changed. Submit from a clean checkout pinned to the intended revision.' >&2
    exit 1
fi
printf 'PINQI source revision: %s\n' "$revision"

runtime=
cleanup() {
    if [[ -n "$runtime" ]]; then rm -rf -- "$runtime"; fi
}
trap cleanup EXIT

# Stage fold files onto node-local /gpu-scratch when available, falling back to DELICS_CACHE on error.
stage_file() {
    local src="$1" dst="$2"
    local src_size dst_size tmp
    src_size=$(stat -Lc%s "$src")
    (
        flock 9
        if [[ -f "$dst" ]]; then
            dst_size=$(stat -c%s "$dst" 2>/dev/null || echo 0)
            if [[ "$dst_size" == "$src_size" ]]; then
                exit 0
            fi
        fi
        tmp="$dst.tmp.$$"
        if cp -L "$src" "$tmp"; then
            mv -f "$tmp" "$dst"
        else
            rm -f "$tmp"
            exit 1
        fi
    ) 9>"$dst.lock"
}

data="$DELICS_CACHE"
if [[ -d /gpu-scratch && -w /gpu-scratch ]]; then
    cache_key=$(printf '%s' "$(realpath "$data")" | sha256sum | cut -c1-16)
    local_data="/gpu-scratch/$USER/delics/$cache_key"
    mkdir -p "$local_data/radial" "$local_data/frames"
    staged_ok=1
    for config in "$experiment"/folds/case*.yaml; do
        case_id=$(basename "$config" .yaml)
        radial="radial/delics_radial_$case_id.h5"
        if ! stage_file "$data/$radial" "$local_data/$radial"; then
            staged_ok=0
            break
        fi
        if [[ "$case_id" != "$fold" ]]; then
            frames="frames/$case_id-t352-c8.h5"
            if ! stage_file "$data/$frames" "$local_data/$frames"; then
                staged_ok=0
                break
            fi
        fi
    done
    if [[ "$staged_ok" == 1 ]]; then
        data="$local_data"
    else
        echo "Warning: /gpu-scratch staging failed; falling back to $DELICS_CACHE" >&2
    fi
fi

# Use offline logging by default. HPC users can opt in to their existing proxy setup.
export WANDB_MODE=${WANDB_MODE:-offline}
if [[ "$WANDB_MODE" == online && -n "${PINQI_PROXYCHAINS_DIR:-}" ]]; then
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
    test -r "$PINQI_PROXYCHAINS_DIR/proxychains.conf"
    test -r "$PINQI_PROXYCHAINS_DIR/libproxychains.so.4"
    ca_source=$("$python" -c 'import certifi; print(certifi.where())')
    runtime=$(mktemp -d)
    cp "$ca_source" "$runtime/cacert.pem"
    export REQUESTS_CA_BUNDLE="$runtime/cacert.pem" SSL_CERT_FILE="$runtime/cacert.pem"
    export PROXYCHAINS_QUIET_MODE=1 WANDB_X_REQUIRE_LEGACY_SERVICE=true
    export PROXYCHAINS_CONF_FILE="$PINQI_PROXYCHAINS_DIR/proxychains.conf"
    export LD_PRELOAD="$PINQI_PROXYCHAINS_DIR/libproxychains.so.4"
fi

export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE MPLBACKEND=Agg
srun --unbuffered "$python" -u -m pinqi_mrf.cli supervised \
    -c "$experiment/x3-320.yaml" -c "$experiment/folds/$fold.yaml" \
    --data.folder "$data/radial" --data.frame_folder "$data/frames" \
    --model.acquisition.reference_dictionary "$DELICS_DICTIONARY" \
    --run_name "$run_name" --checkpoint_name "$run_name" "$@"
