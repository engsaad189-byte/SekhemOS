[CmdletBinding()]
param(
    [string[]]$SelectedRepos = @(),
    [switch]$SkipClone
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ExternalRoot = Join-Path $ProjectRoot "external"
$Repositories = @{
    "litellm" = "BerriAI/litellm"
    "one_api" = "songquanpeng/one-api"
    "ollama" = "ollama/ollama"
    "llama_cpp" = "ggerganov/llama.cpp"
    "localai" = "mudler/LocalAI"
    "free_llm_api_resources" = "cheahjs/free-llm-api-resources"
    "llm_guard" = "protectai/llm-guard"
    "nemo_guardrails" = "NVIDIA/NeMo-Guardrails"
    "garak" = "NVIDIA/garak"
    "promptfoo" = "promptfoo/promptfoo"
    "presidio" = "microsoft/presidio"
    "gitleaks" = "gitleaks/gitleaks"
    "omniparser" = "microsoft/OmniParser"
    "open_interpreter" = "OpenInterpreter/open-interpreter"
    "cua" = "trycua/cua"
    "ui_tars_desktop" = "bytedance/UI-TARS-desktop"
    "browser_use" = "browser-use/browser-use"
    "openhands" = "All-Hands-AI/OpenHands"
}
$Targets = @{
    "free_llm_api_resources" = "free-llm-api-resources"
    "omniparser" = "OmniParser"
    "ui_tars_desktop" = "UI-TARS-desktop"
}

New-Item -ItemType Directory -Force -Path $ExternalRoot | Out-Null
foreach ($Name in $SelectedRepos) {
    if (-not $Repositories.ContainsKey($Name)) {
        throw "Unknown stack project id: $Name"
    }
    if ($SkipClone) {
        continue
    }
    $DirectoryName = $Targets[$Name]
    if (-not $DirectoryName) {
        $DirectoryName = $Name
    }
    $Destination = Join-Path $ExternalRoot $DirectoryName
    if (Test-Path (Join-Path $Destination ".git")) {
        Write-Host "$Name already has a checkout; leaving it unchanged."
        continue
    }
    if (Test-Path $Destination) {
        throw "Destination exists but is not a Git checkout: $Destination"
    }
    $Repository = $Repositories[$Name]
    & git clone --depth 1 "https://github.com/$Repository.git" $Destination
    if ($LASTEXITCODE -ne 0) {
        throw "Clone failed for selected project $Name"
    }
}

$Ports = @{
    "LiteLLM" = 4000
    "One-API" = 3000
    "Ollama" = 11434
    "llama.cpp" = 8080
    "LocalAI" = 8081
    "OpenHands" = 3001
}
Write-Host "Local stack port checks (127.0.0.1):"
foreach ($Entry in $Ports.GetEnumerator()) {
    $Client = [System.Net.Sockets.TcpClient]::new()
    try {
        $Async = $Client.BeginConnect("127.0.0.1", [int]$Entry.Value, $null, $null)
        $Connected = $Async.AsyncWaitHandle.WaitOne(500)
        if ($Connected -and $Client.Connected) {
            Write-Host "  $($Entry.Key): reachable"
        } else {
            Write-Host "  $($Entry.Key): unavailable (optional)"
        }
    } finally {
        $Client.Dispose()
    }
}

$EnvFile = Join-Path $ProjectRoot ".env"
if (-not (Test-Path $EnvFile)) {
    Write-Warning ".env is not present. Create it with Google OAuth and provider keys; this script never prints secret values."
} else {
    $RequiredNames = @("GOOGLE_CLIENT_ID", "GOOGLE_CLIENT_SECRET", "MISSION_RESEARCH_ALLOWED_HOSTS")
    $EnvText = Get-Content -Raw -Path $EnvFile
    foreach ($Name in $RequiredNames) {
        if ($EnvText -notmatch "(?m)^\s*$([regex]::Escape($Name))\s*=\s*\S+") {
            Write-Warning ".env is missing a non-empty $Name setting."
        } else {
            Write-Host ".env setting present: $Name"
        }
    }
    $ProviderKeys = @("GROQ_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY", "CEREBRAS_API_KEY", "MISTRAL_API_KEY")
    $ConfiguredProviders = 0
    foreach ($Name in $ProviderKeys) {
        if ($EnvText -match "(?m)^\s*$([regex]::Escape($Name))\s*=\s*\S+") {
            $ConfiguredProviders++
        }
    }
    if ($ConfiguredProviders -eq 0) {
        Write-Warning "No Free-LLM API key is configured; a local Ollama service may still be used."
    } else {
        Write-Host "Free-LLM provider keys present: $ConfiguredProviders (values not shown)"
    }
}

Write-Host "Selected stack check complete. Optional services are not installed or started automatically."
