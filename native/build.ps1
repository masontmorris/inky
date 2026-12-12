# Run in an x64 Visual Studio developer shell with CMake and Ninja on PATH.
$ErrorActionPreference = 'Stop'
$work = Join-Path $PSScriptRoot 'build'
$src = Join-Path $work 'llama.cpp'
$bin = Join-Path $PSScriptRoot 'bin'
$pin = '88405c1afe4557e6e90e078650d94d61a3a568aa'
New-Item -ItemType Directory -Force -Path $work,$bin | Out-Null
if (!(Test-Path "$src/.git")) {
    git clone --depth 1 --branch b13171 https://github.com/ggml-org/llama.cpp.git $src
    if ($LASTEXITCODE) { throw 'llama.cpp clone failed' }
}
if ((git -C $src rev-parse HEAD) -ne $pin) { throw 'Unexpected llama.cpp revision' }
$patch = Join-Path $PSScriptRoot 'loops.patch'
git -C $src apply --reverse --check --ignore-space-change $patch 2>$null
if ($LASTEXITCODE) {
    git -C $src apply --ignore-space-change $patch
    if ($LASTEXITCODE) { throw 'Loop patch failed' }
}
cmake -S $PSScriptRoot -B "$work/out" -G Ninja "-DLLAMA_SOURCE=$src" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF
if ($LASTEXITCODE) { throw 'Configuration failed' }
cmake --build "$work/out" --target llama -j 6
if ($LASTEXITCODE) { throw 'Build failed' }
Copy-Item "$work/out/bin/*.dll" $bin -Force

# Load CUDA dynamically so rebuilding the bridge requires only MSVC.
foreach ($asset in (Get-Content "$PSScriptRoot/cuda.json" -Raw | ConvertFrom-Json)) {
    $file = Join-Path $work $asset.name
    if (!(Test-Path $file)) {
        curl.exe -fSL --retry 3 $asset.browser_download_url -o "$file.part"
        if ($LASTEXITCODE) { throw "Failed to fetch $file" }
        Move-Item -LiteralPath "$file.part" -Destination $file
    }
    if ("sha256:$((Get-FileHash $file).Hash)" -ne $asset.digest) { throw "Wrong SHA256 for $file" }
    if ($asset.name.StartsWith("cudart-")) {
        tar.exe -xf $file -C $bin cudart64_12.dll cublas64_12.dll cublasLt64_12.dll
    } else {
        tar.exe -xf $file -C $bin ggml-cuda.dll
    }
    if ($LASTEXITCODE) { throw "Could not extract $file" }
}
foreach ($dll in 'inky','ggml','ggml-base','ggml-cpu','ggml-cuda','cudart64_12','cublas64_12','cublasLt64_12') {
    if (!(Test-Path "$bin/$dll.dll")) { throw "Missing $dll.dll" }
}
Write-Host "Built $bin/inky.dll"
