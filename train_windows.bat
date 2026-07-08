@echo off
REM train_windows.bat — start BuildMC AI training on Windows using DirectML (AMD RX 6600)

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"

C:\Users\jonag\BuildMCDev\buildmc-ai-py310\Scripts\python.exe train_directml.py
