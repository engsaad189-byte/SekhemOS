[CmdletBinding()]
param(
    [switch]$Update
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ExternalRoot = Join-Path $ProjectRoot "external"
$null = New-Item -ItemType Directory -Force -Path $ExternalRoot

$GitIgnore = Get-Content -Raw -Path (Join-Path $ProjectRoot ".gitignore")
if ($GitIgnore -notmatch "(?m)^external/\*$") {
    Write-Warning ".gitignore is missing the external/* ignore rule."
}

$Repositories = [ordered]@{
    "browser-use" = "https://github.com/browser-use/browser-use.git"
    "open-interpreter" = "https://github.com/OpenInterpreter/open-interpreter.git"
    "OmniParser" = "https://github.com/microsoft/OmniParser.git"
    "UI-TARS-desktop" = "https://github.com/bytedance/UI-TARS-desktop.git"
    "garak" = "https://github.com/NVIDIA/garak.git"
    "promptfoo" = "https://github.com/promptfoo/promptfoo.git"
    "gitleaks" = "https://github.com/gitleaks/gitleaks.git"
    "litellm" = "https://github.com/BerriAI/litellm.git"
    "one-api" = "https://github.com/songquanpeng/one-api.git"
}

foreach ($Entry in $Repositories.GetEnumerator()) {
    $Destination = Join-Path $ExternalRoot $Entry.Key
    if (Test-Path (Join-Path $Destination ".git")) {
        if ($Update) {
            Write-Host "Updating $($Entry.Key)"
            & git -C $Destination pull --ff-only
            if ($LASTEXITCODE -ne 0) { throw "Failed to update $($Entry.Key)" }
        } else {
            Write-Host "Skipping $($Entry.Key) (already cloned)"
        }
    } else {
        if (Test-Path $Destination) {
            throw "Refusing unsafe destination: $Destination"
        }
        Write-Host "Cloning $($Entry.Key)"
        & git clone --depth 1 $Entry.Value $Destination
        if ($LASTEXITCODE -ne 0) { throw "Failed to clone $($Entry.Key)" }
    }
}

$Tools = [ordered]@{
    "docker" = "https://docs.docker.com/get-docker/"
    "ollama" = "https://ollama.com/download"
    "node" = "https://nodejs.org/"
    "git" = "https://git-scm.com/downloads"
    "python" = "https://www.python.org/downloads/"
}
Write-Host ""
Write-Host "Tool availability:"
foreach ($Entry in $Tools.GetEnumerator()) {
    $Command = Get-Command $Entry.Key -ErrorAction SilentlyContinue
    $Status = if ($Command) { "FOUND" } else { "MISSING" }
    Write-Host ("{0,-12} {1,-8} {2}" -f $Entry.Key, $Status, $Entry.Value)
}

Write-Host ""
Write-Host "Local port status:"
foreach ($Port in @(8000, 11434, 4000, 6333, 3000, 9090, 3310)) {
    $Client = [System.Net.Sockets.TcpClient]::new()
    try {
        $Async = $Client.BeginConnect("127.0.0.1", $Port, $null, $null)
        $Connected = $Async.AsyncWaitHandle.WaitOne(300)
        $Status = if ($Connected -and $Client.Connected) { "LIVE" } else { "OFFLINE" }
        Write-Host ("127.0.0.1:{0,-5} {1}" -f $Port, $Status)
    } finally {
        $Client.Dispose()
    }
}
