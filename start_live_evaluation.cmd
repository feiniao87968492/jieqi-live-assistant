@echo off
cd /d "%~dp0"
python -m live_evaluation
if errorlevel 1 pause
