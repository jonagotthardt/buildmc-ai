@echo off
REM run_api_server.bat — start the BuildMC AI HTTP API server on Windows

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"
set PYTHONPATH=.

C:\Users\jonag\BuildMCDev\buildmc-ai-py310\Scripts\python.exe -m buildmc_ai.api.server
