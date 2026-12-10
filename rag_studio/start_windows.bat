@echo off
REM RAG Studio launcher for Windows. Double-click this file.
REM First run: creates a private Python environment (.venv) and installs the packages.
REM Every run: starts the app and opens http://127.0.0.1:5050 in your browser.
cd /d "%~dp0"

set "PY="
where py >nul 2>nul && py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY=py -3"
if not defined PY (
  where python >nul 2>nul && python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
  echo.
  echo   Python 3.10 or newer was not found.
  echo   Install it from https://www.python.org/downloads/
  echo   IMPORTANT: tick "Add python.exe to PATH" in the installer, then run this file again.
  echo.
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo First-time setup: creating the Python environment...
  %PY% -m venv .venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)
if not exist ".venv\.installed" (
  echo Installing packages ^(needs internet, takes 1-3 minutes the first time^)...
  ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 ( echo Package install failed. Check your internet connection and try again. & pause & exit /b 1 )
  echo done> ".venv\.installed"
)
if not exist ".env" copy ".env.example" ".env" >nul

echo.
echo   Starting RAG Studio... your browser will open at http://127.0.0.1:5050
echo   Keep this window open while you use the app. Close it to stop.
echo.
".venv\Scripts\python.exe" app.py
pause
