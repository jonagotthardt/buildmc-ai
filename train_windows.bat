@echo off
REM train_windows.bat — start BuildMC AI training on Windows using DirectML (AMD RX 6600)

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"

.venv\Scripts\python.exe train_directml.py
