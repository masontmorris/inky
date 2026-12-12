param([string]$Directory = (Join-Path $PSScriptRoot 'models'))
$ErrorActionPreference = 'Stop'
$name = 'Inkling-2-Mini-Base-Q4_K_M.gguf'
$sha256 = '3f4d81cb57adcb9dd1e3bd119262953484ed62392cb8285e9af5f24574cf214d'
$folder = New-Item -ItemType Directory -Force -Path $Directory
$file = Join-Path $folder.FullName $name
if (!(Test-Path -LiteralPath $file)) {
    $partial = "$file.part"
    $remaining = 17478087296
    if (Test-Path -LiteralPath $partial) {
        $remaining -= (Get-Item -LiteralPath $partial).Length
    }
    if ($remaining -gt 0) {
        if ($folder.PSDrive.Free -lt $remaining) { throw "Insufficient disk space for $name" }
        curl.exe -fL --retry 3 -C - "https://huggingface.co/lyraaaa/Inkling-2-Mini-Base-Q4_K_M-GGUF/resolve/main/$name" -o $partial
        if ($LASTEXITCODE) { throw 'Download failed. Rerun to resume.' }
    }
    if ((Get-FileHash -LiteralPath $partial).Hash -ne $sha256) { throw "Checksum mismatch for $partial" }
    Move-Item -LiteralPath $partial -Destination $file
} elseif ((Get-FileHash -LiteralPath $file).Hash -ne $sha256) {
    throw "Checksum mismatch for $file"
}
$env:INKY_MODEL = $file
Write-Host "Verified $file"
