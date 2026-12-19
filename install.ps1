# evsearch installer for Windows.
#
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Anatidaephobic/evsearch/main/install.ps1 | iex"
#
# or, from a clone:  .\install.ps1
#
# It installs uv if needed, installs the `evsearch` command with llama.cpp, puts it on your PATH,
# downloads the EmbeddingGemma 2 model (about 1 GB), times it on your graphics card (`evsearch tune`)
# and offers PyTorch (NVIDIA CUDA or AMD ROCm) only when that would index your files much faster.
# Run it again at any time to update or repair the install.
#
# When run through `irm | iex` you can't pass parameters, so each one also reads an environment
# variable: EVSEARCH_GPU, EVSEARCH_GFX, EVSEARCH_REF, EVSEARCH_SKIP_MODEL=1, EVSEARCH_NO_MODIFY_PATH=1,
# EVSEARCH_YES=1.

param(
    # Install PyTorch straight away instead of llama.cpp first: auto, nvidia, amd or cpu.
    # auto looks at the graphics cards in this PC. Leave it empty for llama.cpp.
    [string]$Gpu = $env:EVSEARCH_GPU,
    # AMD only: your card's gfx target (for example gfx1012), if the installer can't tell it from the name.
    [string]$GfxTarget = $env:EVSEARCH_GFX,
    # The branch or tag to install when not run from a clone.
    [string]$Ref = $(if ($env:EVSEARCH_REF) { $env:EVSEARCH_REF } else { "main" }),
    # Don't download the model now (evsearch downloads it the first time it needs it).
    [switch]$SkipModel = ($env:EVSEARCH_SKIP_MODEL -eq "1"),
    # Don't add the evsearch folder to your PATH.
    [switch]$NoModifyPath = ($env:EVSEARCH_NO_MODIFY_PATH -eq "1"),
    # Answer yes to every question (installing ffmpeg).
    [switch]$Yes = ($env:EVSEARCH_YES -eq "1")
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"   # Windows PowerShell 5.1 downloads far slower with the progress bar on.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 3072  # TLS 1.2

$Repo = "Anatidaephobic/evsearch"
$Package = "evsearch"
$Python = "3.13"

# AMD's ROCm build of PyTorch, as tested on an RX 5500 XT.
$RocmIndex = "https://repo.amd.com/rocm/whl-multi-arch/"
$RocmTorch = "2.12.0+rocm7.14.1"
$RocmTorchvision = "0.27.0+rocm7.14.1"
$RocmPython = "3.12"

function Say([string]$Text) { Write-Host "==> $Text" -ForegroundColor Cyan }
function Warn([string]$Text) { Write-Host "warning: $Text" -ForegroundColor Yellow }
function Fail([string]$Text) { Write-Host "error: $Text" -ForegroundColor Red; throw $Text }

# Runs a program and stops on a non-zero exit code. Windows PowerShell 5.1 turns a program's stderr
# into errors when output is redirected, so stderr must not stop the script by itself.
function Run([string]$Exe, [string[]]$Arguments) {
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try { & $Exe @Arguments | Out-Host } finally { $ErrorActionPreference = $saved }
    if ($LASTEXITCODE -ne 0) { Fail "$([IO.Path]::GetFileName($Exe)) $($Arguments -join ' ') failed (exit code $LASTEXITCODE)" }
}

function Ask([string]$Question) {
    if ($Yes) { return $true }
    # With no one at the keyboard (input redirected), don't wait for an answer: treat it as no.
    try { if ([Console]::IsInputRedirected) { return $false } } catch { }
    try { $answer = Read-Host "$Question [Y/n]" } catch { return $false }
    return ($answer -eq "" -or $answer -match "^[Yy]")
}

# --- uv -------------------------------------------------------------------------------------------

function Find-Uv {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($dir in @("$env:USERPROFILE\.local\bin", "$env:USERPROFILE\.cargo\bin", "$env:LOCALAPPDATA\Programs\uv")) {
        if (Test-Path "$dir\uv.exe") { return "$dir\uv.exe" }
    }
    return $null
}

$Uv = Find-Uv
if (-not $Uv) {
    Say "Installing uv, the Python package manager evsearch uses (https://docs.astral.sh/uv/)"
    if ($NoModifyPath) { $env:UV_NO_MODIFY_PATH = "1" }
    $installer = Invoke-RestMethod https://astral.sh/uv/install.ps1
    & ([scriptblock]::Create($installer))
    $Uv = Find-Uv
    if (-not $Uv) { Fail "uv was installed but can't be found. Open a new terminal and run this installer again." }
}
Say "Using $(& $Uv --version)"

# --- Which graphics card --------------------------------------------------------------------------

function Get-AmdGfxTarget([string]$Name) {
    # Desktop Radeon cards that AMD's multi-arch index builds for. Integrated graphics are left out.
    $table = @(
        @("RX 5500|RX 5300", "gfx1012"),
        @("RX 5600|RX 5700", "gfx1010"),
        @("RX 6800|RX 6900|RX 6950", "gfx1030"),
        @("RX 6700|RX 6750", "gfx1031"),
        @("RX 6600|RX 6650", "gfx1032"),
        @("RX 6400|RX 6500", "gfx1034"),
        @("RX 7900", "gfx1100"),
        @("RX 7700|RX 7800", "gfx1101"),
        @("RX 7600", "gfx1102"),
        @("RX 9070", "gfx1201"),
        @("RX 9060", "gfx1200")
    )
    foreach ($row in $table) { if ($Name -match $row[0]) { return $row[1] } }
    return $null
}

$cards = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
$nvidia = $cards | Where-Object { $_ -match "NVIDIA" } | Select-Object -First 1
$amd = $cards | Where-Object { $_ -match "Radeon" -and $_ -notmatch "Radeon\(TM\) Graphics|Vega \d+ Graphics" } | Select-Object -First 1

$Gpu = "$Gpu".ToLower()
$WithTorch = [bool]$Gpu
# Which PyTorch build would fit, for now or for later if `evsearch tune` finds it worth it.
function Resolve-TorchGpu([string]$Wanted) {
    if ($Wanted -eq "" -or $Wanted -eq "auto") {
        if ($nvidia) { $Wanted = "nvidia" } elseif ($amd) { $Wanted = "amd" } else { $Wanted = "cpu" }
    }
    if ($Wanted -eq "amd") {
        if (-not $script:GfxTarget) { $script:GfxTarget = Get-AmdGfxTarget "$amd" }
        if (-not $script:GfxTarget) {
            Warn "Can't tell which ROCm build fits '$amd'. Using the CPU version of PyTorch instead."
            Warn "If your card is supported, run the installer again with EVSEARCH_GFX set to its gfx target."
            $Wanted = "cpu"
        }
    }
    if ($Wanted -notin @("nvidia", "amd", "cpu")) { Fail "EVSEARCH_GPU must be auto, nvidia, amd or cpu, not '$Wanted'." }
    return $Wanted
}
if ($WithTorch) {
    $Gpu = Resolve-TorchGpu $Gpu
    switch ($Gpu) {
        "nvidia" { Say "Graphics card: $(if ($nvidia) { $nvidia } else { 'NVIDIA' }). Installing PyTorch with CUDA." }
        "amd" { Say "Graphics card: $(if ($amd) { $amd } else { 'AMD' }) ($GfxTarget). Installing AMD's ROCm build of PyTorch." }
        "cpu" { Say "Installing the CPU version of PyTorch." }
    }
}

# --- Source ---------------------------------------------------------------------------------------

$Temp = Join-Path ([IO.Path]::GetTempPath()) ("evsearch-install-" + [Guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Path $Temp | Out-Null
$Source = $null
if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot "pyproject.toml")) -and
    (Select-String -Path (Join-Path $PSScriptRoot "pyproject.toml") -Pattern "name = `"$Package`"" -Quiet)) {
    $Source = $PSScriptRoot
    Say "Installing from this folder: $Source"
} else {
    Say "Downloading evsearch ($Ref)"
    $zip = Join-Path $Temp "source.zip"
    Invoke-WebRequest -UseBasicParsing "https://github.com/$Repo/archive/$Ref.zip" -OutFile $zip
    Expand-Archive $zip -DestinationPath (Join-Path $Temp "src")
    $Source = (Get-ChildItem (Join-Path $Temp "src") -Directory | Select-Object -First 1).FullName
}

# Pin everything to the versions in uv.lock, the ones CI tests, except the PyTorch packages,
# which come from the index that matches the graphics card.
$constraints = Join-Path $Temp "constraints.txt"
$saved = $ErrorActionPreference; $ErrorActionPreference = "Continue"
$lines = & $Uv export --frozen --no-hashes --no-emit-project --no-dev --all-extras --no-header --directory $Source 2>$null
$ErrorActionPreference = $saved
if ($LASTEXITCODE -ne 0) { Fail "Couldn't read uv.lock in $Source" }
$basePins = $lines | Where-Object { $_ -match "^[A-Za-z0-9]" -and $_ -notmatch "^(torch|torchvision|triton|nvidia-|cuda-)" }
$torchPins = $lines | Where-Object { $_ -match "^(torch|torchvision)==" }

# --- Install ----------------------------------------------------------------------------------

$sourceUri = ([Uri](Resolve-Path $Source).Path).AbsoluteUri

function Install-Evsearch {
    $pins = $basePins
    if ($WithTorch -and $Gpu -ne "amd") { $pins += $torchPins }
    [IO.File]::WriteAllLines($constraints, [string[]]$pins)
    $extras = $(if ($WithTorch) { "windows-ocr,torch" } else { "windows-ocr" })
    $requirement = "$Package[$extras] @ $sourceUri"
    $toolPython = $(if ($WithTorch -and $Gpu -eq "amd") { $RocmPython } else { $Python })
    $backend = $(switch ($Gpu) { "nvidia" { "auto" } default { "cpu" } })
    $installArgs = @("tool", "install", "--force", "--python", $toolPython)
    if ($WithTorch) {
        $installArgs += @("--torch-backend", $backend)
        Say "Installing the evsearch command with PyTorch (a large download that can take a few minutes)"
    } else {
        Say "Installing the evsearch command"
    }
    $installArgs += "--constraints"
    try {
        Run $Uv ($installArgs + @($constraints, $requirement))
    } catch {
        if (-not ($WithTorch -and $Gpu -eq "nvidia")) { throw }
        # The CUDA index for your driver may not have the exact version in uv.lock. Let uv pick one.
        Warn "Trying again with the newest PyTorch that your driver's CUDA index has"
        $looser = Join-Path $Temp "constraints-no-torch.txt"
        [IO.File]::WriteAllLines($looser, [string[]]($pins | Where-Object { $_ -notmatch "^(torch|torchvision)==" }))
        Run $Uv ($installArgs + @($looser, $requirement))
    }
    $script:toolDir = (& $Uv tool dir).Trim()
    $script:binDir = (& $Uv tool dir --bin).Trim()
    $script:toolPy = Join-Path $script:toolDir "$Package\Scripts\python.exe"
    $script:evsearch = Join-Path $script:binDir "evsearch.exe"

    if ($WithTorch -and $Gpu -eq "amd") {
        Say "Replacing PyTorch with AMD's ROCm build for $GfxTarget"
        Run $Uv @("pip", "install", "--python", $script:toolPy, "--reinstall-package", "torch", "--reinstall-package", "torchvision",
                  "--index-url", $RocmIndex, "torch[device-$GfxTarget]==$RocmTorch", "torchvision==$RocmTorchvision")
    }
}
Install-Evsearch

if (-not $NoModifyPath) {
    Run $Uv @("tool", "update-shell")
}
if (($env:PATH -split ";") -notcontains $binDir) { $env:PATH = "$binDir;$env:PATH" }

# --- ffmpeg ---------------------------------------------------------------------------------------

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget -and (Ask "evsearch needs ffmpeg to read audio files. Install it with winget?")) {
        $saved = $ErrorActionPreference; $ErrorActionPreference = "Continue"
        & winget install --id Gyan.FFmpeg --exact --silent --accept-package-agreements --accept-source-agreements | Out-Host
        $ErrorActionPreference = $saved
        if ($LASTEXITCODE -ne 0) { Warn "winget couldn't install ffmpeg. Audio files will be skipped until it's installed." }
        else { Say "ffmpeg is installed. Open a new terminal for it to be on your PATH." }
    } else {
        Warn "ffmpeg isn't installed, so audio files will be skipped. Install it with: winget install Gyan.FFmpeg"
    }
}

# --- Model and check ------------------------------------------------------------------------------

if (-not $SkipModel) {
    Say "Downloading the EmbeddingGemma 2 model (about 1 GB, only the first time)"
    # Without Developer Mode, Windows can't make the symlinks the Hugging Face cache prefers. It copies
    # instead, which works fine, so skip the long warning about it.
    $env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
    Run $evsearch @("pull")

    Say "Checking which runtime is fastest on this computer (about a minute)"
    $saved = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    $tuneJson = (& $evsearch tune --json 2>$null) -join "`n"
    $tuneExit = $LASTEXITCODE
    $ErrorActionPreference = $saved
    $tune = $null
    if ($tuneExit -eq 0) { try { $tune = $tuneJson | ConvertFrom-Json } catch { } }
    if (-not $tune) {
        Warn "The runtime check failed, so evsearch will use llama.cpp's defaults. Run evsearch tune to see why."
    } elseif (-not $WithTorch -and $tune.offer.pytorch) {
        $question = "PyTorch would index your files about $($tune.offer.gain_percent)% faster on this graphics card. Download it (about $($tune.offer.download_gb) GB)?"
        if (Ask $question) {
            $WithTorch = $true
            $Gpu = Resolve-TorchGpu "auto"
            Install-Evsearch
            Run $evsearch @("tune")
        }
    }
}

Say "Checking the install"
$saved = $ErrorActionPreference; $ErrorActionPreference = "Continue"
$info = (& $evsearch info 2>$null) -join "`n"
$ErrorActionPreference = $saved
$backendLine = ($info -split "`n" | Where-Object { $_ -match '"backend"' } | Select-Object -First 1)
if ($backendLine) { Write-Host $backendLine.Trim() }
if (($nvidia -or $amd) -and $backendLine -notmatch "cuda|NVIDIA|GeForce|RTX|Radeon|ROCm") {
    Warn "evsearch isn't using your graphics card. Run 'evsearch info' to see which device it found."
}

Write-Host ""
Say "evsearch is installed."
Write-Host "  Search window: see https://github.com/$Repo#run-the-search-window"
Write-Host "  Index a folder:  evsearch watch `"$([Environment]::GetFolderPath('MyDocuments'))`" --max-minutes 10"
Write-Host "  Search:          evsearch search `"what you're looking for`""
if (-not $NoModifyPath) { Write-Host "  Open a new terminal first, so evsearch is on your PATH." }
Write-Host "  Update: run this installer again. Remove: uv tool uninstall $Package"

Remove-Item -Recurse -Force $Temp -ErrorAction SilentlyContinue
