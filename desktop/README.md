# desktop/ — the optional window (Windows-first, unsigned)

Plain words: a thin desktop shell around the same local app you already run in a browser. It exists for people who want CNNbuddy in its own window with a system tray icon (the bottom-right icons area on Windows).

## What it is / is not

- **Is**: an Electron app (Electron = a framework that wraps a web page in a desktop window) that starts the backend and opens CNNbuddy without browser chrome. Tray menu: Hide, Quit, Start-with-Windows.
- **Is not**: a new engine. It bundles **no** PyTorch/TensorFlow; `install.bat` remains the installer of record. Uninstalling the shell loses nothing.

## Build it yourself (Windows, needs Node)

```bat
cd desktop
npm ci
npm run dist
:: → desktop\dist\CNNbuddy-Setup-<version>.exe   (NSIS installer)
```

**Signing**: builds are **unsigned** unless `CSC_LINK` and `CSC_KEY_PASSWORD` (base64 cert + password) are set as repo secrets — SmartScreen will warn on unsigned installers, exactly like any open-source app without a certificate. CI builds it on `v*` tags via `.github/workflows/desktop.yml`.

## Honest limitations

- Windows-first; macOS keeps the double-clickable `CNNbuddy.app` launcher instead (in the repo root).
- Closing the window hides to the tray by default — the server keeps running until you Quit from the tray. That's intentional (you asked for it), but it means "closing" isn't "stopping".
- Not on the Microsoft Store; no auto-update mechanism yet.
