@echo off
REM setup_zluda_windows.bat — one-click installer for ZLUDA + Unsloth on Windows

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"

powershell -ExecutionPolicy Bypass -File setup_zluda_windows.ps1

pause
