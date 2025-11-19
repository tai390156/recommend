#!/usr/bin/env bash

set -euo pipefail

INPUT_DIR="/home/taisei/research/main/input_image"
RESULT_DIR="/home/taisei/research/main/result"
SALAD_DIR="/home/taisei/research/SALAD"
PY_SCRIPT="${SALAD_DIR}/create_clustering.py"
PRETRAIN_DIR="${SALAD_DIR}/pretrained_models"

shopt -s nullglob
image_list=("${INPUT_DIR}"/*.png)
shopt -u nullglob

if [ ${#image_list[@]} -eq 0 ]; then
  echo "入力画像が見つかりませんでした: ${INPUT_DIR}/*.png" >&2
  exit 1
fi

for image_path in "${image_list[@]}"; do
  image_filename="$(basename "${image_path}")"
  image_stem="${image_filename%.*}"

  target_dir="${RESULT_DIR}/${image_stem}"
  mkdir -p "${target_dir}"

  echo "Processing ${image_filename}"
  python "${PY_SCRIPT}" \
    --images "${image_path}" \
    --pretrained-model-path "${PRETRAIN_DIR}" \
    --n-clusters 2 \
    --sample-factor 500
done

