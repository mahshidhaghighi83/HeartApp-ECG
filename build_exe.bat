@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Build HeartApp.exe

if not exist model.joblib (
  echo model.joblib was not found next to this file. Copy it here first, then run this script again.
  pause
  exit /b 1
)

python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Install it from python.org and tick "Add python.exe to PATH".
  pause
  exit /b 1
)

echo Installing build tools. This may take a few minutes the first time...
python -m pip install -r requirements.txt pyinstaller
if errorlevel 1 goto :fail

echo Building. This takes several minutes...
python -m PyInstaller --noconfirm --clean --name HeartApp --onedir --console ^
  --add-data "index.html;." --add-data "model.joblib;." --collect-data wfdb app.py
if errorlevel 1 goto :fail

echo.
echo Done. Your program is the folder: dist\HeartApp
echo Run dist\HeartApp\HeartApp.exe . To share it, zip the whole dist\HeartApp folder.
pause
exit /b 0

:fail
echo.
echo The build failed. Copy the last lines of the messages above and send them to get help.
pause
exit /b 1
