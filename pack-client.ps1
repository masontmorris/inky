# The portable client contains only the UI and a dependency-free Node launcher.
$ErrorActionPreference = 'Stop'
Push-Location (Join-Path $PSScriptRoot 'frontend')
try {
    if (!(Test-Path -LiteralPath 'node_modules/.bin/vite.cmd')) {
        npm.cmd ci
        if ($LASTEXITCODE) { throw 'Frontend dependency installation failed.' }
    }
    npm.cmd run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
    Compress-Archive -LiteralPath 'client.mjs','dist' -DestinationPath '../inky-client.zip' -Force
    Write-Host 'Unzip inky-client.zip on the client and run node client.mjs <server-address> with Node 20 or newer.'
} finally {
    Pop-Location
}
