# BuildMC AI — Windows Setup

This guide sets up the BuildMC AI engine on **Windows** for the RX 6600.

> Important: this is a **Windows** path. Native Linux + ROCm is still faster for training, but Windows keeps your desktop system clean.

## What works on Windows

- **Chat inference** via `llama.cpp` with **Vulkan** acceleration (uses the RX 6600).
- **LoRA training** via PyTorch + **DirectML** (slower than ROCm, but runs on Windows).
- **API server** (`run_api_server.bat`) for the launcher.
- **Feedback collection** and dataset generation.

## Install

1. Open **PowerShell** (as normal user).
2. Run the installer:

```powershell
.\setup_windows.ps1
```

This installs:
- Python 3.10
- PyTorch 2.4.1 + DirectML
- Transformers, PEFT, TRL, Datasets
- `llama-cpp-python` with Vulkan support
- BuildMC AI requirements

## Start the API server

Double-click:

```
run_api_server.bat
```

The server listens on `http://localhost:8787` and is used by the BuildMC Launcher.

## Start training

Double-click:

```
train_windows.bat
```

Training uses DirectML on the RX 6600.

> If you get out-of-memory errors with large models, close browsers/games and try a smaller base model in `train_windows.bat` (e.g. `microsoft/Phi-2` or `HuggingFaceTB/SmolLM-135M`).

## Troubleshooting

- **DirectML not found:** Re-run `setup_windows.ps1`.
- **Vulkan not used for inference:** check that `llama-cpp-python` was installed with `GGML_VULKAN=ON`. Re-install with:
  ```powershell
  $env:CMAKE_ARGS="-DGGML_VULKAN=ON"; .venv\Scripts\python.exe -m pip install llama-cpp-python --force-reinstall --no-cache-dir
  ```
- **Out of memory during training:** use a smaller model or reduce `max_seq_length` in `train_windows.bat`.
