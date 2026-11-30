@echo off
rem One-time setup for the IceFrog demo. Run from the icefrog\demo folder.
cd /d "%~dp0"
if not exist "..\venv\Scripts\activate.bat" (
  echo Could not find ..\venv. Put the demo folder inside the icefrog folder.
  exit /b 1
)
call ..\venv\Scripts\activate.bat
echo [1/3] Installing FastAPI and uvicorn into the project venv...
python -m pip install -r backend\requirements.txt || exit /b 1
where npm >nul 2>nul || (echo Node.js is not installed. Install the LTS version from https://nodejs.org and reopen Command Prompt. & exit /b 1)
cd frontend
echo [2/3] Downloading frontend packages...
call npm install || exit /b 1
echo [3/3] Building the frontend...
call npm run build || exit /b 1
echo.
echo Setup finished. Start the demo with start.bat
