#!/bin/bash
# Submit one job per subject. Run from the repository root.
set -euo pipefail
: "${DELICS_CACHE:?Set DELICS_CACHE}"
: "${DELICS_DICTIONARY:?Set DELICS_DICTIONARY}"
if [[ -n ${WANDB_RUN_ID:-} ]]; then
    printf 'Unset WANDB_RUN_ID before submitting multiple folds.\n' >&2
    exit 1
fi
experiment=experiments/delics
PINQI_REVISION=$(git rev-parse HEAD)
export PINQI_REVISION
test -r "$DELICS_DICTIONARY"
for config in "$experiment"/folds/case*.yaml; do
    case_id=$(basename "$config" .yaml)
    test -r "$DELICS_CACHE/radial/delics_radial_$case_id.h5"
    test -r "$DELICS_CACHE/frames/$case_id-t352-c8.h5"
done
for config in "$experiment"/folds/case*.yaml; do
    case_id=$(basename "$config" .yaml)
    job=$(sbatch --parsable --job-name="delics-$case_id" "$experiment/slurm/train.slurm" "$case_id" "$@")
    printf '%s\t%s\n' "$case_id" "$job"
done
