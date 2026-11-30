@echo off
rem Starts the IceFrog demo backend (which also serves the built frontend) and opens the browser.
cd /d "%~dp0"
call ..\venv\Scripts\activate.bat
if not exist "frontend\dist\index.html" (
  echo The frontend is not built yet. Run setup.bat first.
  exit /b 1
)
start "" cmd /c "timeout /t 3 >nul & start http://localhost:8000"
cd backend
python -m uvicorn main:app --port 8000
