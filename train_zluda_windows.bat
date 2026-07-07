@echo off
REM train_zluda_windows.bat — start BuildMC AI training with ZLUDA + Unsloth on RX 6600

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"
set PYTHONPATH=.
set ZLUDA_NIGHTLY=1

%USERPROFILE%\ZLUDA\zluda.exe -- .venv\Scripts\python.exe train_zluda.py
