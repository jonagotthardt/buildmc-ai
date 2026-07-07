#!/bin/bash
set -e

# Workaround for a ROCm packaging bug on Linux Mint/Ubuntu:
# /usr/bin/rocm-smi and /etc/alternatives/rocm-smi form a symlink cycle
# because /bin is a symlink to /usr/bin. linuxdeploy aborts while scanning
# /usr/bin. Temporarily break the cycle by moving the symlink aside.

ROCM_SMI="/usr/bin/rocm-smi"
ROCM_SMI_BAK="/usr/bin/rocm-smi.bak.desktop-build"

restore_rocm_smi() {
  if [ -L "$ROCM_SMI_BAK" ] && [ ! -L "$ROCM_SMI" ]; then
    sudo mv "$ROCM_SMI_BAK" "$ROCM_SMI"
  fi
}

trap restore_rocm_smi EXIT

if [ -L "$ROCM_SMI" ]; then
  sudo mv "$ROCM_SMI" "$ROCM_SMI_BAK"
fi

cargo tauri build --bundles appimage
