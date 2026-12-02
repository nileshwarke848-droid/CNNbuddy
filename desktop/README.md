# CNNbuddy for Windows — standalone app and developer launcher

## Standalone Windows installer

The standalone installer build is wired through `scripts/build-standalone-windows.ps1` and the **Standalone Windows app** workflow in GitHub Actions. It still needs its first successful real-Windows build and install test before it can be called ready for everyday use.

It includes the CNNbuddy desktop window, the built-in web screens, a private Python runtime, and the CPU version of the AI engine. People who install the finished `.exe` do **not** need to install Python, Node, or download the source-code folder separately. **Training datasets are not bundled in the installer.** The installer includes the AI engine, not MNIST/CIFAR or user data; built-in picture sets are downloaded only if the user selects them, and users can upload their own data.

To build it yourself on Windows, install Python 3.11 and Node 20, clone this repo, then run PowerShell from the repo folder:

```powershell
.\scripts\build-standalone-windows.ps1
```

The finished installer is written to `desktop\dist\CNNbuddy-Setup-*.exe`. It is **unsigned by default**, so Windows may show a warning. A publisher certificate is needed to sign it. Never bypass a warning for an installer unless you trust where it came from.

The build keeps user projects and training files out of the installation folder. The app stores its working data under `%APPDATA%\CNNbuddy` (your Windows account’s private app-data folder), so reinstalling or updating this standalone app does not intentionally remove that data. It does not automatically move projects from an older browser or cloned-repo install; export your project file and keep separate copies of custom datasets and trained `.pt` weights before switching.

## Developer-only launcher

`install-desktop.bat` and `start-desktop.bat` remain as a convenient developer launcher for a cloned source checkout. That route still needs `install.bat` first and is **not** the standalone installer. The standalone `.exe` created by the script above is the independent end-user route.

## Current limits

- The standalone installer is Windows-only in this first packaging step.
- It includes the CPU AI engine, not CUDA/NVIDIA libraries. Training uses the computer's CPU.
- The Windows installer is not code-signed unless signing credentials are configured in the build environment.
- The app does not include an automatic update service yet. Install a newer trusted installer to update it; your user data is stored separately.
- The existing opt-in LAN features still require a trusted network and explicit setup. Keep them off unless you need them.
- The build checks both the downloaded installer and the unpacked app files against the 3,000,000,000-byte cap and stops instead of publishing an oversized build. The cap is for CNNbuddy itself; your own datasets and saved models use your computer's separate storage.
- The Windows build script smoke-tests the bundled engine and packaged desktop app before making the installer. This is still not a substitute for installing and using the installer on several real Windows computers.
- A standalone package build must be run on Windows. The Linux development preview cannot prove the Windows installer works on a real Windows PC.
