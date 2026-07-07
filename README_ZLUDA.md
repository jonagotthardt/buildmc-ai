# BuildMC AI — ZLUDA Setup for Windows (AMD RX 6600)

ZLUDA lets PyTorch/Unsloth think your AMD GPU is an NVIDIA CUDA GPU. This is the fastest way to train on RX 6600 under Windows.

## Prerequisites (manual, needs Admin)

1. **Install AMD HIP SDK 6.2.4**
   - Download from AMD: https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html
   - Run the installer as Administrator.
   - Default path: `C:\Program Files\AMD\ROCm\6.2`

2. **Add HIP to PATH**
   - Open System Environment Variables.
   - Add `C:\Program Files\AMD\ROCm\6.2\bin` to the `Path` variable.
   - Add new system variable `HIP_PATH` = `C:\Program Files\AMD\ROCm\6.2`
   - Reboot.

3. **Install HIP SDK Extension for ZLUDA** (needed for ML / PyTorch)
   - Download from ZLUDA releases page: https://github.com/lshqqytiger/ZLUDA/releases
   - File: `HIP_SDK_extension.zip`
   - Extract into `C:\Program Files\AMD\ROCm\6.2` (overwrite existing files).

4. **Install ROCm libraries for gfx1032 (RX 6600)**
   - Download the gfx1032 library pack from: https://github.com/likelovewant/ROCmLibs-for-gfx1103-AMD780M-APU/releases
   - Extract the `library` folder into `C:\Program Files\AMD\ROCm\6.2\bin\rocblas\library` (overwrite).

## Automatic part (run as normal user)

5. **Run the ZLUDA + Unsloth installer:**
   - Double-click `setup_zluda_windows.bat`
   - This downloads ZLUDA, creates a Python 3.10 venv, installs PyTorch + Unsloth (CUDA variant), and patches the venv for ZLUDA.

6. **Run training:**
   - Double-click `train_zluda_windows.bat`

## How it works

- `setup_zluda_windows.ps1` downloads `ZLUDA-nightly-windows-rocm6-amd64.zip` from GitHub.
- It extracts ZLUDA into `%USERPROFILE%\ZLUDA`.
- It creates a new Python venv `buildmc-ai-zluda` with PyTorch CUDA + Unsloth.
- It copies ZLUDA's `nvcuda.dll` into the venv's Python directory so PyTorch loads it automatically.
- `train_zluda_windows.bat` sets `ZLUDA_NIGHTLY=1` and runs the training script.

## Troubleshooting

- **"hipBLASLt unsupported"**: This is expected for RX 6600, PyTorch will use hipblas.
- **Out of memory**: Use smaller models (e.g. `SmolLM-360M`) or reduce `max_seq_length`.
- **"CUDA not available"**: Check that `HIP_PATH` is set and `nvcuda.dll` from ZLUDA is in the venv.
