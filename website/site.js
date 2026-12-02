const releaseStatus = document.getElementById('releaseStatus')
const downloadButton = document.getElementById('downloadButton')
const releaseEndpoint = 'https://api.github.com/repos/nileshwarke848-droid/CNNbuddy/releases/latest'
const stableAssetName = 'CNNbuddy-Setup.exe'

function mb(bytes) {
  return `${(bytes / (1024 * 1024)).toFixed(0)} MB`
}

async function findLatestInstaller() {
  try {
    const response = await fetch(releaseEndpoint, {
      headers: { Accept: 'application/vnd.github+json' },
      cache: 'no-store',
    })
    if (!response.ok) throw new Error('No public release yet')
    const release = await response.json()
    const installer = release.assets?.find((asset) => asset.name === stableAssetName)
    if (!installer) throw new Error('The latest release does not include the installer yet')

    downloadButton.href = installer.browser_download_url
    downloadButton.textContent = `Download Windows installer · ${mb(installer.size)}`
    downloadButton.classList.remove('disabled')
    downloadButton.removeAttribute('aria-disabled')
    releaseStatus.textContent = `Version ${release.tag_name} · download size ${mb(installer.size)}. Windows may still warn because the installer is unsigned.`
  } catch {
    downloadButton.removeAttribute('href')
    downloadButton.classList.add('disabled')
    downloadButton.setAttribute('aria-disabled', 'true')
    releaseStatus.textContent = 'The first standalone Windows release is not published yet. The installer link will appear here when it is ready.'
  }
}

findLatestInstaller()
