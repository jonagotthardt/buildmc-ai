# BuildMC AI — Linux Training Setup

This guide installs the BuildMC AI training pipeline on native Ubuntu 22.04 with an AMD GPU (tested for RX 6600 / gfx1032).

> **Note:** WSL2 does **not** expose the AMDGPU kernel driver to ROCm, so GPU training must run on a native Linux install or a VM with GPU passthrough. Dual-boot Ubuntu on a fast SSD is the recommended path.

## 1. Install Ubuntu 22.04

- Create a bootable USB with the Ubuntu 22.04 ISO.
- Install Ubuntu on a separate partition/disk (e.g. 150 GB on D: or E: after shrinking in Windows Disk Management).
- Boot into Ubuntu and install any available updates.

## 2. Copy the BuildMC AI repo

Mount the Windows drive and copy the project to your Linux home directory, or clone it from Git:

```bash
cd ~
cp -r /mnt/c/Users/jonag/CascadeProjects/buildmc-ai .
cd buildmc-ai
```

## 3. Run the installer

```bash
bash setup_linux.sh
```

This installs:
- AMD GPU driver (`amdgpu-dkms`) and ROCm 6.3.4
- PyTorch 2.5.1 with ROCm 6.2 support
- Unsloth, transformers, trl, peft, bitsandbytes
- BuildMC AI runtime requirements

After the script finishes, **reboot or log out and back in** so the `render`/`video` group changes take effect.

## 4. Train

Make sure feedback / SFT data is in `data/datasets/sft.jsonl`. Then run:

```bash
bash train_linux.sh
```

The script sets `HSA_OVERRIDE_GFX_VERSION=10.3.0` because the RX 6600 (gfx1032) is not officially supported by ROCm, but gfx1030 works.

## 5. Output

After training you will find:
- `data/models/phi-4-mini-buildmc/adapter/` — LoRA adapter
- `data/models/phi-4-mini-buildmc/model.gguf` — quantized GGUF model (if Unsloth export succeeded)
- `data/models/best_model.gguf` — copy used by the launcher

## Troubleshooting

- `rocminfo` shows no GPU: reboot and check `groups` contains `render` and `video`.
- OOM during training: lower `max_seq_length` or increase `gradient_accumulation_steps` in `train_linux.sh`.
- HIP out-of-memory: set `export PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` in `train_linux.sh`.
