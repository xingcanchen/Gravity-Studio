@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" call Rebuild.cmd
if not exist ".venv\Scripts\python.exe" exit /b 1
".venv\Scripts\python.exe" studio.py %*
if errorlevel 1 pause
