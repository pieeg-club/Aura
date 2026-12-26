@echo off
REM One-time setup for Aura Calibrate (Windows). Needs Python 3.12 from python.org (tick "Add to PATH").
cd /d %~dp0
echo Creating Python environment...
where py >nul 2>nul
if %errorlevel%==0 (
  py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv
) else (
  python -m venv .venv
)
if not exist .venv\Scripts\python.exe (
  echo Could not create the environment. Install Python 3.12 from https://www.python.org and run setup.bat again.
  pause
  exit /b 1
)
.venv\Scripts\python -m pip install --upgrade pip
echo Installing libraries (about 2 minutes)...
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -c "import calib_model, aura_core, synthetic; print('OK - libraries installed')"
echo.
echo Setup finished. Start the app with run.bat
pause
