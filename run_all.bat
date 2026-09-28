@echo off
echo ========================================================
echo   Launching OcuScan Clinical Diagnostic Platform
echo ========================================================
start "OcuScan Backend API (Port 8000)" cmd /k "%~dp0run_backend.bat"
timeout /t 3 /nobreak >nul
start "OcuScan Frontend Workstation (Port 3000)" cmd /k "%~dp0run_frontend.bat"
echo Services launched! Backend: http://127.0.0.1:8000 | Frontend: http://localhost:3000
