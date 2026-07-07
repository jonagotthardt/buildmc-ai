@echo off
REM setup_windows.bat — one-click installer for BuildMC AI on Windows

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"

powershell -ExecutionPolicy Bypass -File setup_windows.ps1

pause
