@echo off
REM run_scheduler.bat — start the BuildMC AI scheduler on Windows

cd /D "%USERPROFILE%\CascadeProjects\buildmc-ai"
set PYTHONPATH=.

C:\Users\jonag\BuildMCDev\buildmc-ai-py310\Scripts\python.exe -m buildmc_ai.scheduler.main
