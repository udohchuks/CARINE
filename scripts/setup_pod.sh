#!/usr/bin/env bash
set -euo pipefail

# Idempotent RunPod setup script. Safe to re-run after every pod restart.
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

export UV_CACHE_DIR="/workspace/.cache/uv"
export UV_PYTHON_INSTALL_DIR="/workspace/.local/python"
export HF_HOME="/workspace/.cache/huggingface"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PATH="$HOME/.local/bin:$PATH"

echo "[1/6] Checking system packages (git, curl, EGL, OpenGL, OSMesa)..."
if command -v apt-get >/dev/null 2>&1; then
    MISSING_PKGS=()
    for pkg in git curl libegl1 libgl1 libosmesa6; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            MISSING_PKGS+=("$pkg")
        fi
    done
    if [ "${#MISSING_PKGS[@]}" -gt 0 ]; then
        echo "  Installing missing packages: ${MISSING_PKGS[*]}"
        apt-get update -qq
        DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "${MISSING_PKGS[@]}"
    else
        echo "  All required system packages are already installed."
    fi
fi

echo "[2/6] Checking uv and persistent /workspace caches..."
mkdir -p "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$HF_HOME"
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
echo "  uv version: $(uv --version)"

echo "[3/6] Updating repository at $REPO_DIR..."
if [ ! -d "$REPO_DIR/.git" ]; then
    echo "  Repository not found at $REPO_DIR."
    echo "  Clone it onto /workspace first with your read-only deploy key, e.g.:"
    echo "    GIT_SSH_COMMAND='ssh -i /workspace/.ssh/deploy_key' git clone <repo-ssh-url> /workspace/robot_agent"
    exit 1
fi
cd "$REPO_DIR"
git config --global --add safe.directory "$REPO_DIR"
git pull --ff-only

echo "[4/6] Syncing Python environment (sim, dev, viz, vla extras)..."
if [ "${NO_VLA:-0}" = "1" ]; then
    uv sync --extra sim --extra dev --extra viz
else
    uv sync --extra sim --extra dev --extra viz --extra vla
fi

echo "[5/6] Running GPU render check (auto: EGL with OSMesa fallback)..."
uv run check-render --gl auto

echo "[6/6] Configuring headless GPU rendering and persistent caches..."
export MUJOCO_GL=egl
echo "  To keep these settings in new shells, add to ~/.bashrc:"
echo "    export MUJOCO_GL=egl"
echo "    export UV_CACHE_DIR=/workspace/.cache/uv"
echo "    export UV_PYTHON_INSTALL_DIR=/workspace/.local/python"
echo "    export HF_HOME=/workspace/.cache/huggingface"
echo "    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
echo "Pod setup complete."
