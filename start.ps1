[CmdletBinding()]
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Fail([string]$Message) {
    [Console]::Error.WriteLine("[inky] $Message")
    exit 1
}

$RootDir = $PSScriptRoot
$Port = if ($env:PORT) { $env:PORT } else { '8765' }
$BindHost = if ($env:HOST) { $env:HOST } else { '127.0.0.1' }
$CheckOnly = $false
$Mode = 'local'
$previousMode = $env:INKY_REMOTE_MODE
$previousKey = $env:INKY_PAIR_KEY

foreach ($arg in $Rest) {
    switch -Regex ($arg) {
        '^(--|-)(network|lan|server|tailscale)$' {
            if ($Mode -ne 'local') { Fail 'Choose one of --network, --tailscale or --server.' }
            $Mode = $Matches[2].ToLowerInvariant()
        }
        '^(--|-)check$' { $CheckOnly = $true }
        default { Fail "Unknown argument '$arg'. Supported: --network, --server, --tailscale, --check." }
    }
}

if ($Port -notmatch '^\d+$' -or [int]$Port -lt 1 -or [int]$Port -gt 65535) {
    Fail "PORT must be an integer from 1 to 65535, got '$Port'."
}

if ($Mode -in 'server','tailscale') {
    $ts = Get-Command tailscale.exe -ErrorAction SilentlyContinue
    if (!$ts) { Fail 'Install Tailscale and connect to your tailnet first.' }
    $state = & $ts.Source status --json | ConvertFrom-Json
    if ($LASTEXITCODE -or $state.BackendState -ne 'Running' -or !$state.Self.Online) {
        Fail 'Tailscale is offline. Connect before starting Inky.'
    }
    $BindHost = $state.Self.TailscaleIPs | Where-Object { $_ -match '^100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]+\.[0-9]+$' } | Select-Object -First 1
    if (!$BindHost) { Fail 'No Tailscale IPv4 address found.' }
} elseif ($Mode -in 'network','lan') {
    $BindHost = '0.0.0.0'
}

$Python = Join-Path $RootDir '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    Fail "Missing $Python. Run: uv venv .venv; uv pip install --python .venv\Scripts\python.exe -r backend\requirements.txt"
}

if ($Mode -ne 'server' -and -not (Test-Path -LiteralPath (Join-Path $RootDir 'frontend\dist\index.html') -PathType Leaf)) {
    Write-Warning "frontend\dist is missing, so only /api will be served. Run: cd frontend; npm ci; npm run build"
}

$DllPath = if ($env:INKY_DLL) { $env:INKY_DLL } else { Join-Path $RootDir 'native\bin\inky.dll' }
if (-not [IO.Path]::IsPathRooted($DllPath)) {
    Fail "INKY_DLL must be an absolute path, got '$DllPath'."
}
if (-not (Test-Path -LiteralPath $DllPath -PathType Leaf)) {
    Fail "Native engine not found at $DllPath. Build it, or set INKY_DLL to an absolute path."
}
$env:INKY_DLL = [IO.Path]::GetFullPath($DllPath)

if ($env:INKY_MODEL) {
    if (-not [IO.Path]::IsPathRooted($env:INKY_MODEL)) {
        Fail "INKY_MODEL must be an absolute path to a .gguf file, got '$($env:INKY_MODEL)'."
    }
    if (-not (Test-Path -LiteralPath $env:INKY_MODEL -PathType Leaf)) {
        Fail "INKY_MODEL file not found: $($env:INKY_MODEL)"
    }
    $env:INKY_MODEL = [IO.Path]::GetFullPath($env:INKY_MODEL)
}
else {
    $local = Join-Path $RootDir 'models/Inkling-2-Mini-Base-Q4_K_M.gguf'
    if (!(Test-Path -LiteralPath $local -PathType Leaf)) {
        Fail 'Set INKY_MODEL to an absolute GGUF path or run .\get-model.ps1.'
    }
    $env:INKY_MODEL = $local
}

if ($Mode -eq 'server') {
    Write-Host "On the client run: node client.mjs ${BindHost}:${Port}"
}
Write-Host "Starting Inky on http://${BindHost}:${Port} ..."
Write-Host "  Engine: $($env:INKY_DLL)"
if ($env:INKY_MODEL) { Write-Host "  Model:  $($env:INKY_MODEL)" }

if ($BindHost -eq '0.0.0.0') {
    $lanIps = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object { $_.IPAddress -notmatch '^(127\.|169\.254\.)' -and $_.InterfaceAlias -notmatch '^(vEthernet|Tailscale)' }
    foreach ($ip in $lanIps) {
        Write-Host "  LAN / iPad / iPhone: http://$($ip.IPAddress):${Port}  ($($ip.InterfaceAlias))"
    }
    $tailscale = Get-Command tailscale -ErrorAction SilentlyContinue
    if ($tailscale) {
        $tsIp = (& $tailscale.Source ip -4 2>$null | Select-Object -First 1)
        if ($tsIp) { Write-Host "  Tailscale:           http://${tsIp}:${Port}" }
    }
}

$serverArgs = @('-m', 'uvicorn', 'server:app', '--host', $BindHost, '--port', $Port)

if ($CheckOnly) {
    Write-Host "Check passed. Would run in $(Join-Path $RootDir 'backend'): $Python $($serverArgs -join ' ')"
    exit 0
}

if ($Mode -in 'server','tailscale') {
    $serverArgs += '--no-proxy-headers'
    if (!$env:INKY_PAIR_KEY) {
        $env:INKY_PAIR_KEY = & $Python -c 'import secrets; print(secrets.token_urlsafe(18))'
        if ($LASTEXITCODE -or !$env:INKY_PAIR_KEY) { Fail 'Failed to create pairing key.' }
    }
    if ($env:INKY_PAIR_KEY -notmatch '^[a-zA-Z0-9_-]{20,128}$') {
        Fail 'INKY_PAIR_KEY must be 20-128 letters, digits, hyphens or underscores.'
    }
    Write-Host "Private pairing key: $env:INKY_PAIR_KEY"
}
Push-Location (Join-Path $RootDir 'backend')
try {
    $env:INKY_REMOTE_MODE = $Mode
    & $Python @serverArgs
    exit $LASTEXITCODE
}
finally {
    $env:INKY_REMOTE_MODE = $previousMode
    $env:INKY_PAIR_KEY = $previousKey
    Pop-Location
}
