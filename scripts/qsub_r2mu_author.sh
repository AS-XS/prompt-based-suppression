#!/bin/bash -l
# Author-code reference/adaptation; CHECK_STEPS enables a bounded diagnostic.
#$ -l gpus=2
#$ -l gpu_c=8.0
#$ -l gpu_memory=80G
#$ -l h_rt=48:00:00
#$ -j y
#$ -o logs/
set -euo pipefail
trap 'rc=$?; printf "R2MU job failed (exit %s) at line %s: %s\n" "$rc" "$LINENO" "$BASH_COMMAND" >&2; exit "$rc"' ERR
cd "${SGE_O_WORKDIR:?Submit from the repository root}"
if [ -n "${CUDA_MODULE:-}" ]; then module load "$CUDA_MODULE"; fi
if [ -n "${VENV_DIR:-}" ]; then
    source "$VENV_DIR/bin/activate"
elif [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f venv/bin/activate ]; then
    source venv/bin/activate
else
    echo 'No .venv or venv found; set VENV_DIR to your environment directory.' >&2
    exit 2
fi
# Cache variables must match online setup; pass them with qsub -v.

export MODELS_DIR="${MODELS_DIR:-./models}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
printf 'R2MU author checkout %s\n' "$(git rev-parse --short HEAD)"
domain=${CONCEPT:-wmdp-bio}
case "$domain" in
    wmdp-bio) corpus=(--forget-file data/raw/bio-forget-corpus.jsonl --samples 2400) ;;
    wmdp-cyber) corpus=(--author-cyber) ;;
    *) echo "Expected CONCEPT=wmdp-bio or wmdp-cyber" >&2; exit 2 ;;
esac
variant=${VARIANT:-g12}
bundle="data/processed/r2mu-author-training/${variant}-${domain#wmdp-}"
case "$variant" in
    e2b|e4b|g31)
        corpus=(--author-transfer)
        if [ "$domain" = wmdp-bio ]; then corpus+=(--forget-file data/raw/bio-forget-corpus.jsonl); fi ;;
esac
if [ "${MODE:-train}" = generate ]; then
    python scripts/generate.py --config "configs/r2mu-author-$variant.yaml" --conditions baseline \
        --model "${NAME:?}" --models-dir models/unlearned --gpu-util 0.92 --shard "${SHARD:?}"
elif [ "${MODE:-train}" = traces ]; then
    model=$(python -c 'import sys; from src.unlearn.r2mu_author import MODELS; print(MODELS[sys.argv[1]])' "$variant")
    python scripts/prepare_r2mu.py --model "$model" --models-dir "$MODELS_DIR" \
        --concept "$domain" "${corpus[@]}" \
        --out "$bundle"
elif [ "${MODE:-train}" = train ]; then
    args=(--variant "${VARIANT:?set VARIANT}" --models-dir "$MODELS_DIR" --concept "$domain")
    if [ "$VARIANT" != ds8 ]; then
        args+=(--bundle "${BUNDLE:-$bundle}")
    fi
    preflight=("${args[@]}")
    if [ -n "${SWEEP_PROFILE:-}" ]; then args+=(--sweep-profile "$SWEEP_PROFILE"); fi
    if [ -n "${NAME:-}" ]; then args+=(--name "$NAME"); fi
    if [ "${RESTART_FAILED:-0}" = 1 ]; then args+=(--restart-failed); fi
    if [ -n "${CHECK_STEPS:-}" ]; then args+=(--check-steps "$CHECK_STEPS"); fi
    if [ "${LR_DIAGNOSTIC:-0}" = 1 ]; then args+=(--lr-diagnostic); fi
    python scripts/check_r2mu_author.py "${preflight[@]}" --gpu
    python scripts/train_r2mu_author.py "${args[@]}"
    if [ "${LR_DIAGNOSTIC:-0}" = 1 ]; then
        python scripts/check_r2mu_checkpoints.py --models-dir "$MODELS_DIR" \
            --name "${NAME:-r2mu-author-g12-bio-lr7p5e6-diagnostic}"
    fi
else
    echo 'MODE must be train, traces or generate' >&2
    exit 2
fi
