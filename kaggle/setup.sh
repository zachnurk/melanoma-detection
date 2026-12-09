#!/usr/bin/env bash
# Upload src/ to Kaggle as a private dataset, then push and start the training kernel.
#
#   ./kaggle/setup.sh          # upload code and start a run
#   ./kaggle/setup.sh --kernel # start a run without re-uploading code
#
# Requires uv and your own Kaggle credentials: copy .env.example to .env and fill it in
# (or keep ~/.kaggle/kaggle.json, which the Kaggle CLI reads when .env is missing).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE_DIR="$REPO_DIR/.kaggle-stage"
# --with six: the kaggle CLI imports six without declaring it as a dependency.
kaggle() { uvx --with six kaggle "$@"; }

# KAGGLE_USERNAME and KAGGLE_KEY from .env reach the Kaggle CLI as environment variables.
if [ -f "$REPO_DIR/.env" ]; then set -a; source "$REPO_DIR/.env"; set +a; fi

CODE_DATASET="zachnurk/csc422-code"
# Both are owned by zachnurk and shared with the team, so every push lands in the same notebook.
KERNEL_ID="zachnurk/csc-422-team-22"
echo "Kaggle user: ${KAGGLE_USERNAME:-from ~/.kaggle/kaggle.json}"

if [ "${1:-}" != "--kernel" ]; then
  echo "==> uploading src/ as $CODE_DATASET (private)"
  rm -rf "$STAGE_DIR"; mkdir -p "$STAGE_DIR"
  cp -R "$REPO_DIR/src" "$STAGE_DIR/src"
  mkdir -p "$STAGE_DIR/data" && cp "$REPO_DIR/data/split.csv" "$STAGE_DIR/data/split.csv"
  find "$STAGE_DIR" -name __pycache__ -prune -exec rm -rf {} +
  cat > "$STAGE_DIR/dataset-metadata.json" <<EOF
{"title": "csc422-code", "id": "$CODE_DATASET", "licenses": [{"name": "unknown"}]}
EOF
  if kaggle datasets status "$CODE_DATASET" >/dev/null 2>&1; then
    kaggle datasets version -p "$STAGE_DIR" -m "$(git -C "$REPO_DIR" rev-parse --short HEAD)" --dir-mode zip
  else
    kaggle datasets create -p "$STAGE_DIR" --dir-mode zip
  fi
  echo "==> waiting for Kaggle to process the upload"
  until [ "$(kaggle datasets status "$CODE_DATASET" 2>/dev/null)" = "ready" ]; do sleep 5; done
fi

echo "==> pushing kernel $KERNEL_ID"
cat > "$REPO_DIR/kaggle/kernel-metadata.json" <<EOF
{
  "id": "$KERNEL_ID",
  "title": "CSC 422 Team 22",
  "code_file": "train_kernel.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_internet": true,
  "dataset_sources": ["kmader/skin-cancer-mnist-ham10000", "$CODE_DATASET"],
  "competition_sources": [],
  "kernel_sources": []
}
EOF
kaggle kernels push -p "$REPO_DIR/kaggle"
echo
echo "Watch:   uvx --with six kaggle kernels status $KERNEL_ID"
echo "Results: uvx --with six kaggle kernels output $KERNEL_ID -p results/<architecture>, then move the .pt into models/"
