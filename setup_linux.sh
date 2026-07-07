#!/bin/bash
# setup_linux.sh — one-shot installer for BuildMC AI training on native Ubuntu 22.04/24.04 + Linux Mint + AMD ROCm
# Run with: bash setup_linux.sh

set -e

echo "[setup_linux] Updating system packages..."
sudo apt update
sudo apt upgrade -y

echo "[setup_linux] Installing base tools..."
sudo apt install -y \
    wget curl git python3-pip python3-venv python3-dev \
    build-essential cmake libstdc++-12-dev \
    linux-headers-generic libssl-dev pkg-config

echo "[setup_linux] Installing AMD GPU driver + ROCm 6.3.4..."
cd /tmp
wget -q https://repo.radeon.com/amdgpu-install/6.3.4/ubuntu/jammy/amdgpu-install_6.3.60304-1_all.deb
sudo dpkg -i amdgpu-install_6.3.60304-1_all.deb
sudo apt update
sudo apt install -y amdgpu-dkms rocm

echo "[setup_linux] Adding ROCm binaries to PATH..."
if [ ! -e /opt/rocm ]; then
    sudo ln -s /opt/rocm-6.3.4 /opt/rocm
fi
if [ ! -f /etc/profile.d/rocm.sh ]; then
    echo 'export PATH="/opt/rocm/bin:$PATH"' | sudo tee /etc/profile.d/rocm.sh
fi

echo "[setup_linux] Adding user to render/video groups..."
sudo usermod -aG render,video "$USER"

echo "[setup_linux] Creating Python virtual environment..."
cd "$(dirname "$0")"
python3 -m venv .venv
source .venv/bin/activate

echo "[setup_linux] Upgrading pip..."
pip install --upgrade pip

echo "[setup_linux] Installing PyTorch for ROCm 6.2..."
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/rocm6.2

echo "[setup_linux] Installing training dependencies (ROCm-safe, no CUDA-only packages)..."
# Unsloth and bitsandbytes are CUDA-only; we use the HuggingFace trainer fallback.
pip install transformers trl peft accelerate huggingface-hub datasets

echo "[setup_linux] Installing BuildMC AI runtime requirements..."
pip install -r requirements.txt

echo "[setup_linux] Creating /dev/kfd udev rule so ROCm works without re-login..."
echo 'KERNEL=="kfd", MODE="0666"' | sudo tee /etc/udev/rules.d/70-kfd.rules
sudo udevadm control --reload-rules
sudo udevadm trigger

echo "[setup_linux] Verifying installation..."
HSA_OVERRIDE_GFX_VERSION=10.3.0 python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA/ROCm available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo "[setup_linux] Done. If GPU is not detected, reboot or log out/in."
