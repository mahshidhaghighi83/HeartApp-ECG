@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Heart Rhythm Analyzer

python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Install it from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

python -c "import numpy, scipy, sklearn, joblib, wfdb" >nul 2>&1
if errorlevel 1 (
  echo Installing the required packages. This happens only the first time...
  python -m pip install -r requirements.txt
)

python app.py
pause
