@echo off
REM CNNbuddy Desktop — opens CNNbuddy in its own window (not a browser tab).
REM Uses the same local install as start.bat: install.bat for the app,
REM install-desktop.bat once for the desktop window.
setlocal EnableExtensions
cd /d "%~dp0"

if not exist backend\.venv\Scripts\python.exe goto :needinstall
if not exist frontend\dist\index.html goto :needinstall
if not exist desktop\node_modules\electron\dist\electron.exe goto :needdesktop

echo Starting CNNbuddy Desktop...
cd desktop
call npm start || goto :startfailed
exit /b 0

:startfailed
echo.
echo CNNbuddy Desktop failed to start. Try start.bat (browser mode), or re-run install-desktop.bat.
pause
exit /b 1

:needinstall
echo Run install.bat first.
pause
exit /b 1

:needdesktop
echo The desktop shell is not installed yet. Run install-desktop.bat once.
pause
exit /b 1
