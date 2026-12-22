<#
.SYNOPSIS
    One-command Windows installer / updater for `ctxir` (universal cp310-abi3 wheel).
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts/install.ps1
    $env:GITHUB_TOKEN="ghp_..."; powershell -ExecutionPolicy Bypass -File scripts/install.ps1 -Version v0.7.0
#>
param(
    [string]$Repo = $(if ($env:CTXIR_REPO) { $env:CTXIR_REPO } else { "arm00pv/ctxir" }),
    [string]$Version = $(if ($env:CTXIR_VERSION) { $env:CTXIR_VERSION } else { "latest" }),
    [string]$Python = $(if ($env:PYTHON) { $env:PYTHON } else { "python" })
)

$ErrorActionPreference = "Stop"

$apiUrl = if ($Version -eq "latest") {
    "https://api.github.com/repos/$Repo/releases/latest"
} else {
    "https://api.github.com/repos/$Repo/releases/tags/$Version"
}

$token = if ($env:GITHUB_TOKEN) { $env:GITHUB_TOKEN } elseif ($env:GH_TOKEN) { $env:GH_TOKEN } else { $null }
$headers = @{ "Accept" = "application/vnd.github+json"; "User-Agent" = "ctxir-installer" }
if ($token) {
    $headers["Authorization"] = "Bearer $token"
}

Write-Host "Fetching ctxir release metadata from $apiUrl..."
$release = Invoke-RestMethod -Uri $apiUrl -Headers $headers
$asset = $release.assets | Where-Object { $_.name -like "*win_amd64*.whl" } | Select-Object -First 1
if (-not $asset) {
    $asset = $release.assets | Where-Object { $_.name -like "*.tar.gz" } | Select-Object -First 1
}
if (-not $asset) {
    throw "No compatible Windows wheel or sdist found in release $($release.tag_name)"
}

$tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("ctxir-install-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $tmpDir | Out-Null
try {
    $outFile = Join-Path $tmpDir $asset.name
    Write-Host "Downloading $($asset.name)..."
    if ($token) {
        $dlHeaders = @{ "Accept" = "application/octet-stream"; "Authorization" = "Bearer $token"; "User-Agent" = "ctxir-installer" }
        Invoke-WebRequest -Uri $asset.url -Headers $dlHeaders -OutFile $outFile
    } else {
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $outFile
    }
    & $Python -m pip install --upgrade $outFile
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Write-Host "Installed ctxir $($release.tag_name) successfully! Verify with: ctxir --help"
} finally {
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpDir
}
