@echo off
echo ========================================================
echo   Starting OcuScan FastAPI Clinical Engine on port 8000
echo ========================================================
cd /d "%~dp0backend"
call venv\Scripts\activate
uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
pause
