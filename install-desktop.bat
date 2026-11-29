@echo off
REM CNNbuddy Desktop — optional separate-window shell for Windows.
REM Runs install.bat first if needed, then installs only the Electron shell.
setlocal EnableExtensions
cd /d "%~dp0"

if not exist backend\.venv\Scripts\python.exe goto :needinstall
if not exist frontend\dist\index.html goto :needinstall

echo.
echo ==========================================================
echo  CNNbuddy Desktop installer
echo  (downloads Electron - one time, about 100 MB)
echo ==========================================================
echo.
cd desktop
call npm install --no-audit --no-fund || goto :error
cd ..
echo.
echo [ok] Desktop shell installed.
echo      Run it:  start-desktop.bat
echo.
pause
exit /b 0

:needinstall
echo Run install.bat first, then run this again.
pause
exit /b 1

:error
echo.
echo [ERROR] Could not install the desktop shell.
echo         Normal browser mode still works:  start.bat
pause
exit /b 1
