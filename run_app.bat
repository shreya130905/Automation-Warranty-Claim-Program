@echo off
setlocal
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" (
  "venv\Scripts\python.exe" -m backend.api_server
  exit /b %errorlevel%
)

if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -m backend.api_server
  exit /b %errorlevel%
)

echo Project environment not found.
echo Create it and install dependencies with:
echo   py -m venv venv
echo   venv\Scripts\python.exe -m pip install -r requirements.txt
echo Then run run_app.bat again.
pause
exit /b 1
