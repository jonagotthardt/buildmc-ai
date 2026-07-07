# GPU Training Setup for AMD RX 6600 on Windows

Your AMD RX 6600 8 GB VRAM is capable of fine-tuning small LLMs (3–4B) with LoRA. However, PyTorch on Windows does not natively support consumer AMD GPUs.

## Recommended path: WSL2 + ROCm

The most reliable way to train on your RX 6600 is inside WSL2 (Windows Subsystem for Linux) with ROCm.

### 1. Install WSL2 and Ubuntu 22.04

```powershell
wsl --install -d Ubuntu-22.04
```

Restart when prompted. Then open Ubuntu 22.04 and update:

```bash
sudo apt update && sudo apt upgrade -y
```

### 2. Install AMD GPU driver on Windows

Download and install the latest AMD Software: Adrenalin Edition for Windows. The driver supports both Windows and WSL2.

### 3. Install ROCm in WSL2

According to community tests (April 2026), ROCm 6.1.3 is the most stable version for WSL2:

```bash
sudo apt install "linux-headers-$(uname -r)" "linux-modules-extra-$(uname -r)"

wget https://repo.radeon.com/amdgpu-install/6.1.3/ubuntu/jammy/amdgpu-install_6.1.3.60103-1_all.deb
sudo apt install ./amdgpu-install_6.1.3.60103-1_all.deb
sudo amdgpu-install -y --usecase=wsl,rocm
```

### 4. Install PyTorch with ROCm

```bash
pip install "torch>=2.4,<2.11.0" --index-url https://download.pytorch.org/whl/rocm6.1
```

### 5. Verify GPU access

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

You should see `True` and `AMD Radeon RX 6600`.

### 6. Install BuildMC AI dependencies in WSL2

```bash
cd /mnt/c/Users/jonag/CascadeProjects/buildmc-ai
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
pip install -r requirements.txt
pip install unsloth
```

### 7. Run training

```bash
python -m buildmc_ai.trainer.train
```

## Alternative: CPU training

If you do not want to use WSL2, the trainer will fall back to CPU. This works but is extremely slow for 3B models. It is only useful for testing.

## Alternative: DirectML / ZLUDA

- **DirectML** is supported by PyTorch but has limited performance for training.
- **ZLUDA** allows running CUDA code on AMD GPUs but is still experimental and not recommended for production training.

## Notes

- RX 6600 is RDNA2. You do not need `HSA_OVERRIDE_GFX_VERSION`.
- RX 7000 series (RDNA3) cards need `HSA_OVERRIDE_GFX_VERSION=11.0.0`.
- Training with 8 GB VRAM requires 4-bit quantization (`load_in_4bit=True`).
- Close Minecraft before starting training to free GPU memory.
