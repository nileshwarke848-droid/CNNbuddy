[CmdletBinding()]
param(
    [switch]$SkipInstall
)

$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$InstallerCapBytes = [int64]3000000000
$Backend = Join-Path $Root 'backend'
$Frontend = Join-Path $Root 'frontend'
$Desktop = Join-Path $Root 'desktop'
$Runtime = Join-Path $Desktop 'runtime'
$VenvPython = Join-Path $Backend '.venv\Scripts\python.exe'

if ($env:OS -ne 'Windows_NT') {
    throw 'This packaging script must run on Windows. It creates a Windows installer.'
}
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw 'Install Python 3.11 first, then run this again.' }
& python -c "import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 13) else 1)"
if ($LASTEXITCODE -ne 0) { throw 'Use Python 3.11 or 3.12 to build the Windows app.' }
if (-not (Get-Command npm -ErrorAction SilentlyContinue)) { throw 'Install Node.js 20 first, then run this again.' }
if ($env:GITHUB_REF_TYPE -eq 'tag' -and $env:GITHUB_REF_NAME -match '^v') {
    $Package = Get-Content (Join-Path $Desktop 'package.json') -Raw | ConvertFrom-Json
    $PackageVersion = $Package.version
    if ($env:GITHUB_REF_NAME -ne "v$PackageVersion") { throw "Release tag $env:GITHUB_REF_NAME does not match desktop version v$PackageVersion. Update desktop/package.json first." }
}

if (-not $SkipInstall) {
    if (-not (Test-Path $VenvPython)) { & python -m venv (Join-Path $Backend '.venv') }
    if ($LASTEXITCODE -ne 0) { throw 'Could not prepare CNNbuddy’s private Python runtime.' }
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw 'Could not update the packaging tools.' }
    & $VenvPython -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4.1' 'torchvision>=0.19.1'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the CPU-only AI engine.' }
    & $VenvPython -m pip install -r (Join-Path $Backend 'requirements.txt') 'pyinstaller==6.14.2'
    if ($LASTEXITCODE -ne 0) { throw 'Could not install CNNbuddy’s Python packages.' }
}
if (-not (Test-Path $VenvPython)) { throw 'CNNbuddy’s private Python runtime is missing. Run without -SkipInstall.' }

Push-Location $Frontend
try {
    if (-not $SkipInstall) {
        & npm ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Could not install the screen-building tools.' }
    }
    & npm run build
    if ($LASTEXITCODE -ne 0) { throw 'Could not build CNNbuddy’s screens.' }
} finally { Pop-Location }

New-Item -ItemType Directory -Force -Path $Runtime | Out-Null
$BackendOutput = Join-Path $Runtime 'backend'
$BuildOutput = Join-Path $Desktop 'build\pyinstaller'
if (Test-Path $BackendOutput) { Remove-Item -Recurse -Force $BackendOutput }
if (Test-Path $BuildOutput) { Remove-Item -Recurse -Force $BuildOutput }
New-Item -ItemType Directory -Force -Path $BackendOutput | Out-Null

Push-Location $Backend
try {
    & $VenvPython -m PyInstaller `
        --noconfirm --clean --onedir --name CNNbuddyBackend `
        --distpath $BackendOutput `
        --workpath $BuildOutput `
        --specpath $BuildOutput `
        --collect-all torch `
        --collect-all torchvision `
        --collect-all fastapi `
        --collect-all starlette `
        --collect-all uvicorn `
        --collect-all multipart `
        --collect-all numpy `
        --collect-all onnx `
        --collect-all cryptography `
        --collect-all pypdf `
        --collect-submodules app `
        --hidden-import app.lan_train_worker `
        --add-data "..\frontend\dist;frontend\dist" `
        main.py
    if ($LASTEXITCODE -ne 0) { throw 'Could not bundle the local AI engine. See the packaging output above.' }
} finally { Pop-Location }

$SharedOutput = Join-Path $Runtime 'shared'
$AssetsOutput = Join-Path $Runtime 'assets'
if (Test-Path $SharedOutput) { Remove-Item -Recurse -Force $SharedOutput }
if (Test-Path $AssetsOutput) { Remove-Item -Recurse -Force $AssetsOutput }
New-Item -ItemType Directory -Force -Path $SharedOutput | Out-Null
Copy-Item -Path (Join-Path $Root 'shared\*') -Destination $SharedOutput -Recurse -Force
New-Item -ItemType Directory -Force -Path $AssetsOutput | Out-Null
Copy-Item (Join-Path $Root 'assets\AppIcon-1024.png') $AssetsOutput

# Start the frozen backend before creating the installer. This catches missing
# bundled libraries and a broken embedded web screen during the Windows build.
$SmokeData = Join-Path $Runtime 'standalone-smoke'
$SmokeLogs = Join-Path $Desktop 'build\standalone-smoke'
New-Item -ItemType Directory -Force -Path $SmokeData, $SmokeLogs | Out-Null
$Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$Listener.Start()
$SmokePort = $Listener.LocalEndpoint.Port
$Listener.Stop()
$PreviousEnvironment = @{
    CNNBUDDY_DATA_DIR = $env:CNNBUDDY_DATA_DIR
    CNNBUDDY_SHARED_DIR = $env:CNNBUDDY_SHARED_DIR
    CNNBUDDY_HOST = $env:CNNBUDDY_HOST
    CNNBUDDY_LAN_GROUPS = $env:CNNBUDDY_LAN_GROUPS
    CNNBUDDY_LAN_TRAINING = $env:CNNBUDDY_LAN_TRAINING
    CNNbuddy_PORT = $env:CNNbuddy_PORT
}
$SmokeOut = Join-Path $SmokeLogs 'backend.stdout.log'
$SmokeErr = Join-Path $SmokeLogs 'backend.stderr.log'
$env:CNNBUDDY_DATA_DIR = $SmokeData
$env:CNNBUDDY_SHARED_DIR = $SharedOutput
$env:CNNBUDDY_HOST = '127.0.0.1'
Remove-Item Env:CNNBUDDY_LAN_GROUPS, Env:CNNBUDDY_LAN_TRAINING -ErrorAction SilentlyContinue
$env:CNNbuddy_PORT = [string]$SmokePort
$SmokeProcess = $null
try {
    $SmokeProcess = Start-Process `
        -FilePath (Join-Path $BackendOutput 'CNNbuddyBackend\CNNbuddyBackend.exe') `
        -WorkingDirectory $SmokeData -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput $SmokeOut -RedirectStandardError $SmokeErr
    $HealthUrl = "http://127.0.0.1:$SmokePort/api/health"
    $deadline = [DateTime]::UtcNow.AddSeconds(90)
    $ready = $false
    while ([DateTime]::UtcNow -lt $deadline -and -not $SmokeProcess.HasExited) {
        try {
            $health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($health.status -eq 'ok') { $ready = $true; break }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) {
        $details = @()
        if (Test-Path $SmokeOut) { $details += Get-Content $SmokeOut -Tail 30 }
        if (Test-Path $SmokeErr) { $details += Get-Content $SmokeErr -Tail 30 }
        throw "The packaged backend did not pass its start-up check. $($details -join ' ')"
    }
    $HomeResponse = Invoke-WebRequest -Uri "http://127.0.0.1:$SmokePort/" -TimeoutSec 10 -UseBasicParsing
    if ($HomeResponse.StatusCode -ne 200 -or $HomeResponse.Content -notmatch 'CNNbuddy') { throw 'The packaged backend started, but the built-in app screen did not load.' }
    Write-Host 'Packaged app check passed: local engine and built-in screens both opened.' -ForegroundColor Green
} finally {
    if ($SmokeProcess -and -not $SmokeProcess.HasExited) {
        & taskkill /PID $SmokeProcess.Id /T /F *> $null
        $SmokeProcess.WaitForExit(10000) | Out-Null
    }
    foreach ($name in @('CNNBUDDY_DATA_DIR', 'CNNBUDDY_SHARED_DIR', 'CNNBUDDY_HOST', 'CNNBUDDY_LAN_GROUPS', 'CNNBUDDY_LAN_TRAINING', 'CNNbuddy_PORT')) {
        $oldValue = $PreviousEnvironment[$name]
        if ($null -eq $oldValue) { Remove-Item "Env:$name" -ErrorAction SilentlyContinue }
        else { Set-Item "Env:$name" $oldValue }
    }
    if (Test-Path $SmokeData) { Remove-Item -Recurse -Force $SmokeData }
}

$DistDir = Join-Path $Desktop 'dist'
if (Test-Path $DistDir) {
    Get-ChildItem $DistDir -Filter 'CNNbuddy-Setup*.exe' | Remove-Item -Force
    $PreviousUnpacked = Join-Path $DistDir 'win-unpacked'
    if (Test-Path $PreviousUnpacked) { Remove-Item -Recurse -Force $PreviousUnpacked }
}

Push-Location $Desktop
try {
    if (-not $SkipInstall) {
        & npm ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Could not install the Windows desktop packaging tools.' }
    }
    & npm run dist
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Windows installer.' }
} finally { Pop-Location }

# Launch the actual packaged desktop app once. Use a temporary Windows app-data
# folder so the check cannot touch a developer's real projects.
$DesktopSmokeRoot = Join-Path $Runtime 'desktop-app-smoke'
New-Item -ItemType Directory -Force -Path $DesktopSmokeRoot | Out-Null
$PreviousAppData = $env:APPDATA
$PreviousPort = $env:CNNbuddy_PORT
$PreviousLanGroups = $env:CNNBUDDY_LAN_GROUPS
$PreviousLanTraining = $env:CNNBUDDY_LAN_TRAINING
$Listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
$Listener.Start()
$DesktopSmokePort = $Listener.LocalEndpoint.Port
$Listener.Stop()
$env:APPDATA = $DesktopSmokeRoot
Remove-Item Env:CNNBUDDY_LAN_GROUPS, Env:CNNBUDDY_LAN_TRAINING -ErrorAction SilentlyContinue
$env:CNNbuddy_PORT = [string]$DesktopSmokePort
$DesktopProcess = $null
try {
    $DesktopProcess = Start-Process `
        -FilePath (Join-Path $DistDir 'win-unpacked\CNNbuddy.exe') `
        -WorkingDirectory (Join-Path $DistDir 'win-unpacked') -WindowStyle Hidden -PassThru
    $HealthUrl = "http://127.0.0.1:$DesktopSmokePort/api/health"
    $deadline = [DateTime]::UtcNow.AddSeconds(90)
    $ready = $false
    while ([DateTime]::UtcNow -lt $deadline -and -not $DesktopProcess.HasExited) {
        try {
            $health = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 2
            if ($health.status -eq 'ok') { $ready = $true; break }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) { throw 'The packaged desktop app did not open its bundled local engine.' }
    $HomeResponse = Invoke-WebRequest -Uri "http://127.0.0.1:$DesktopSmokePort/" -TimeoutSec 10 -UseBasicParsing
    if ($HomeResponse.StatusCode -ne 200 -or $HomeResponse.Content -notmatch 'CNNbuddy') { throw 'The installed desktop app did not show the CNNbuddy screen.' }
    Write-Host 'Packaged desktop check passed: the app opened its own engine and screen.' -ForegroundColor Green
} finally {
    if ($DesktopProcess -and -not $DesktopProcess.HasExited) {
        & taskkill /PID $DesktopProcess.Id /T /F *> $null
        $DesktopProcess.WaitForExit(10000) | Out-Null
    }
    if ($null -eq $PreviousAppData) { Remove-Item Env:APPDATA -ErrorAction SilentlyContinue }
    else { $env:APPDATA = $PreviousAppData }
    if ($null -eq $PreviousPort) { Remove-Item Env:CNNbuddy_PORT -ErrorAction SilentlyContinue }
    else { $env:CNNbuddy_PORT = $PreviousPort }
    if ($null -eq $PreviousLanGroups) { Remove-Item Env:CNNBUDDY_LAN_GROUPS -ErrorAction SilentlyContinue }
    else { $env:CNNBUDDY_LAN_GROUPS = $PreviousLanGroups }
    if ($null -eq $PreviousLanTraining) { Remove-Item Env:CNNBUDDY_LAN_TRAINING -ErrorAction SilentlyContinue }
    else { $env:CNNBUDDY_LAN_TRAINING = $PreviousLanTraining }
    if (Test-Path $DesktopSmokeRoot) { Remove-Item -Recurse -Force $DesktopSmokeRoot }
}

$DistDir = Join-Path $Desktop 'dist'
$Installer = Get-ChildItem $DistDir -Filter 'CNNbuddy-Setup-*.exe' | Where-Object { $_.Name -ne 'CNNbuddy-Setup.exe' } | Select-Object -First 1
if (-not $Installer) { throw 'The Windows installer was not created.' }
$StableInstaller = Join-Path $DistDir 'CNNbuddy-Setup.exe'
Copy-Item $Installer.FullName $StableInstaller -Force

$InstallerBytes = (Get-Item $StableInstaller).Length
if ($InstallerBytes -ge $InstallerCapBytes) { throw 'The installer is 3 GB or larger. This build is stopped to keep the download below the agreed 3 GB limit.' }
$UnpackedDir = Join-Path $DistDir 'win-unpacked'
if (Test-Path $UnpackedDir) {
    $InstalledBytes = [int64]((Get-ChildItem $UnpackedDir -File -Recurse | Measure-Object -Property Length -Sum).Sum)
    if ($InstalledBytes -ge $InstallerCapBytes) { throw 'The installed app files are 3 GB or larger. This build is stopped to keep the app below the agreed 3 GB limit.' }
} else {
    throw 'The Windows packaging tool did not leave its unpacked app folder, so the installed-size limit could not be checked.'
}

$InstallerMB = [math]::Round($InstallerBytes / 1000000, 0)
$InstalledMB = [math]::Round($InstalledBytes / 1000000, 0)
Write-Host ''
Write-Host 'Standalone Windows installer is ready:' -ForegroundColor Green
Write-Host $StableInstaller
Write-Host "Download size: about $InstallerMB MB. Installed app files: about $InstalledMB MB. Both are checked against the 3 GB cap."
