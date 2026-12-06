@echo off
REM CNNbuddy — one-shot installer for Windows.
REM   git clone https://github.com/nileshwarke848-droid/CNNbuddy.git
REM   cd CNNbuddy
REM   install.bat
REM Then: start.bat  (opens http://localhost:8000)
setlocal EnableExtensions
cd /d "%~dp0"

echo.
echo ==========================================================
echo  CNNbuddy installer - visual CNN builder, runs on this PC
echo ==========================================================
echo.

where python >nul 2>&1 || goto :nopython
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" || goto :nopython
python --version
where node >nul 2>&1 || goto :nonode
node --version
where npm >nul 2>&1 || goto :nonode
echo [ok] Python and Node found

echo.
echo [1/4] Creating the engine (one-time, CPU-only PyTorch ~200 MB)...
REM --clear: if an earlier attempt left a half-made .venv behind, rebuild it
REM instead of failing. The .venv folder is the installer's own scratch space;
REM it never holds user data, so clearing it is always safe.
python -m venv --clear backend\.venv || goto :error
backend\.venv\Scripts\python.exe -m pip install --upgrade pip --quiet
backend\.venv\Scripts\pip.exe install --quiet --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.1" "torchvision>=0.19.1" || goto :error
backend\.venv\Scripts\pip.exe install --quiet -r backend\requirements.txt || goto :error
echo [ok] Backend ready

echo.
echo [2/4] Building the web app...
cd frontend
call npm ci --no-audit --no-fund
if errorlevel 1 call npm install --no-audit --no-fund
call npm run build || goto :error
cd ..
echo [ok] Web app built

echo.
echo [3/4] Preparing the tiny synthetic demo dataset...
backend\.venv\Scripts\python.exe scripts\make_toy_dataset.py

echo.
echo [4/4] Optional smoke test of pre-made architectures (~1 min)...
if /I "%CNNbuddy_SKIP_BENCH%"=="1" (
  echo [skip] CNNbuddy_SKIP_BENCH=1
) else (
  python -c "import socket; s=socket.socket(); s.settimeout(0.4); s.connect(('127.0.0.1', 8000))" >nul 2>&1
  if not errorlevel 1 (
    echo [skip] Port 8000 is already in use - smoke test skipped, your other app keeps running.
  ) else (
    start "cnnbuddy-smoketest" /min backend\.venv\Scripts\python.exe backend\main.py
    timeout /t 6 /nobreak >nul
    backend\.venv\Scripts\python.exe scripts\benchmark_presets.py || echo [warn] benchmark skipped - fine, the Combiner just hides the checkmarks
    taskkill /fi "WINDOWTITLE eq cnnbuddy-smoketest" /f >nul 2>&1
  )
)

echo.
echo ==========================================================
echo  DONE. CNNbuddy is installed.
echo.
echo  Run it:    start.bat
echo  Then open: http://localhost:8000
echo.
echo  Everything stays on this PC - your data never leaves it.
echo ==========================================================
echo.
pause
exit /b 0

:nopython
echo.
echo [ERROR] Python not found. Install Python 3.9+ from https://www.python.org/downloads/
echo         IMPORTANT: tick "Add python.exe to PATH" in the installer.
pause
exit /b 1

:nonode
echo.
echo [ERROR] Node.js not found. Install the LTS from https://nodejs.org/ (green button).
pause
exit /b 1

:error
echo.
echo [ERROR] Something failed above. Re-running install.bat is safe (it never deletes your data).
echo.
echo If the failure above mentions "[WinError 5] Access is denied", Windows or your
echo antivirus blocked CNNbuddy from creating its own folder. In that case:
echo   1. Close this window and restart the PC (clears stuck file locks).
echo   2. In this folder open backend\ and delete the half-made .venv folder if it
echo      is there (in Explorer: View - Show - tick "Hidden items" to see it).
echo   3. Right-click install.bat and choose "Run as administrator".
echo   4. Still blocked? Temporarily pause your antivirus real-time protection,
echo      run install.bat again, then turn the protection back on.
pause
exit /b 1
