@echo off
REM CNNbuddy — run it. Serves the whole app on http://localhost:8000
setlocal EnableExtensions
cd /d "%~dp0"

if not exist backend\.venv\Scripts\python.exe goto :notinstalled
if not exist frontend\dist\index.html goto :notinstalled

echo.
echo CNNbuddy is starting...
echo.
echo    Open:  http://localhost:8000
echo    Stop:  press Ctrl+C in this window
echo.

start "" cmd /c "timeout /t 4 /nobreak >nul & start \"\" http://localhost:8000"
backend\.venv\Scripts\python.exe backend\main.py
exit /b 0

:notinstalled
echo Run install.bat first.
pause
exit /b 1
