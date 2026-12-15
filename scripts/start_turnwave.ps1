# One-command Turnwave: keep the 2B model hot, use the fast LFM direct-audio
# path, and open the loopback UI.
#
#   pwsh -File scripts/start_turnwave.ps1                 # LFM voice, full duplex with echo downgrade
#   pwsh -File scripts/start_turnwave.ps1 -HalfDuplex     # speaker-safe half duplex
#   pwsh -File scripts/start_turnwave.ps1 -Heretic        # Heretic 5-trial research candidate
#   pwsh -File scripts/start_turnwave.ps1 -Strong         # classic abliterated strong candidate
#   pwsh -File scripts/start_turnwave.ps1 -Jarvis         # tools/ASR, LFM voice, optional underneath
#   pwsh -File scripts/start_turnwave.ps1 -Jarvis -Underneath custom
#   pwsh -File scripts/start_turnwave.ps1 -JarvisVoice    # deterministic tools/ASR, Piper Alan
#   pwsh -File scripts/start_turnwave.ps1 -NoServer       # app only
#   pwsh -File scripts/start_turnwave.ps1 -ContextSize 1536
param(
    [switch]$NoServer,
    [switch]$Jarvis,
    [switch]$JarvisVoice,
    [switch]$Heretic,
    [switch]$Strong,
    [switch]$HalfDuplex,
    [string]$Underneath = '',
    [ValidateSet(1024, 1280, 1536)][int]$ContextSize = 1280
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

function ConvertTo-WslPath {
    param([Parameter(Mandatory)][string]$Path)
    $full = [System.IO.Path]::GetFullPath($Path)
    if ($full -match '^([A-Za-z]):\\(.*)$') {
        return "/mnt/$($Matches[1].ToLowerInvariant())/$($Matches[2] -replace '\\', '/')"
    }
    throw "Cannot map '$Path' to a WSL path; use a local drive checkout for the WSL launcher."
}
$wslLauncher = "$(ConvertTo-WslPath $repo)/scripts/start_lfm3_product.sh"
$voicePort = if ($env:LOCALVOICE_LFM3_PORT) { [int]$env:LOCALVOICE_LFM3_PORT } else { 8090 }
$env:LOCALVOICE_LFM3_PORT = [string]$voicePort
$health = "http://127.0.0.1:$voicePort/health"

# -Jarvis/-JarvisVoice switch back to HTTP because the deterministic tools/ASR
# path needs LFM3Client methods (asr_text/tts/chat_text).
$jarvisMode = [bool]($Jarvis -or $JarvisVoice)
if (-not $PSBoundParameters.ContainsKey('ContextSize')) {
    # 1280 is the 4 GB product default for both paths. 1536 is the validated
    # direct-audio context for machines with headroom. 1024 is debug-only: the
    # measured peak was higher than 1280 and it was stopped at 19/20 turns.
    $ContextSize = 1280
}
$modeLabel = if ($JarvisVoice) {
    'JARVIS tools/ASR + Piper Alan'
} elseif ($Jarvis) {
    'JARVIS tools/ASR + LFM3 voice'
} elseif ($Strong) {
    'LFM3 direct audio [Abliterated Strong]'
} elseif ($Heretic) {
    'LFM3 direct audio [Heretic research candidate]'
} else {
    'LFM3 direct audio'
}
if ($Strong) {
    $env:LOCALVOICE_LFM3_VARIANT = 'research'
    $env:LOCALVOICE_LFM3_RESEARCH_MODEL = "$(ConvertTo-WslPath $repo)/models/LFM3-Omni-2B-abliterated-strong/strong-q4.gguf"
    $env:LOCALVOICE_LFM3_RESEARCH_PROJECTOR = "$(ConvertTo-WslPath $repo)/models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
    $env:LOCALVOICE_DEFAULT_VOICE_MODEL = 'strong'
} elseif ($Heretic) {
    $env:LOCALVOICE_LFM3_VARIANT = 'research'
    $env:LOCALVOICE_LFM3_RESEARCH_MODEL = "$(ConvertTo-WslPath $repo)/models/LFM3-Omni-2B-research-study/research-q4.gguf"
    $env:LOCALVOICE_LFM3_RESEARCH_PROJECTOR = "$(ConvertTo-WslPath $repo)/models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
    $env:LOCALVOICE_DEFAULT_VOICE_MODEL = 'research'
} else {
    $env:LOCALVOICE_LFM3_VARIANT = 'standard'
    $env:LOCALVOICE_DEFAULT_VOICE_MODEL = 'standard'
}

$env:LOCALVOICE_BACKEND = 'lfm3'
$env:LOCALVOICE_TRANSPORT = if ($jarvisMode) { 'http' } else { 'realtime' }
$env:LOCALVOICE_SERVER = "http://127.0.0.1:$voicePort"
$env:LOCALVOICE_REALTIME = "ws://127.0.0.1:$voicePort/v1/realtime"
$env:LOCALVOICE_FLOOR_MODE = 'reversible'
# Ask for full duplex. The app keeps the reversible floor and downgrades to
# half duplex when measured echo cancellation is too weak. -HalfDuplex skips
# that request and keeps the speaker-safe microphone guard.
if ($HalfDuplex) {
    $env:LOCALVOICE_DUPLEX = 'half'
} else {
    $env:LOCALVOICE_DUPLEX = 'full'
}
if ($Underneath -and $Underneath -notin @('opencode-go', 'opencode-zen', 'custom')) {
    throw "-Underneath must be opencode-go, opencode-zen, or custom"
}
if ($Underneath) {
    $env:LOCALVOICE_UNDERNEATH = $Underneath
}
$env:LOCALVOICE_EOT_MODEL = 'smart-turn'
$env:LOCALVOICE_EOT_TIMEOUT_MS = '2000'
# 1100 ms clears the measured 560-980 ms sentence-pause band; 600 ms did not.
$env:LOCALVOICE_EOT_FIRST_QUERY_MS = '1100'
$env:LOCALVOICE_EOT_MIN_COMMIT_MS = '1100'
$env:LOCALVOICE_EOT_FIRST_THRESHOLD = '0.95'
$env:LOCALVOICE_EOT_THRESHOLD = '0.90'
$env:LOCALVOICE_CONTEXT_TURNS = '8'
$env:LOCALVOICE_CONTEXT_SIZE = [string]$ContextSize
# The measured 4 GB profile keeps the multimodal projector in host memory.
# Without MMOFFLOAD=0 the model plus projector can exceed the 4 GB card.
$env:MMOFFLOAD = '0'
# WSL does not inherit arbitrary Windows environment variables. Share the
# context size, projector placement, and optional Ubuntu model directory.
$wslEnv = @($env:WSLENV -split ':' | Where-Object { $_ })
foreach ($name in @('LOCALVOICE_CONTEXT_SIZE', 'MMOFFLOAD', 'LOCALVOICE_LFM3_PORT', 'LOCALVOICE_LFM3_VARIANT', 'LOCALVOICE_LFM3_MODEL_DIR', 'LOCALVOICE_LFM3_RESEARCH_MODEL', 'LOCALVOICE_LFM3_RESEARCH_PROJECTOR', 'LOCALVOICE_LLAMA_POLL')) {
    if ($wslEnv -notcontains $name) {
        $wslEnv += $name
    }
}
$env:WSLENV = $wslEnv -join ':'
if (-not $env:LOCALVOICE_START_MUTED) {
    $env:LOCALVOICE_START_MUTED = '1'
}
$env:LOCALVOICE_KV_TYPE = 'q8_0'
# llama.cpp defaults to poll 50, which busy-waits and can pin a core while the
# resident server has no request. 0 sleeps until the next turn.
$env:LOCALVOICE_LLAMA_POLL = '0'
$env:LOCALVOICE_FLASH_ATTN = 'on'
$env:LOCALVOICE_PARALLEL = '1'
$env:LOCALVOICE_PREBUFFER_MS = '300'
$env:LOCALVOICE_TEMP = '0'

# This launcher owns the local voice backend. LOCALVOICE_AGENT would make the
# cloud model the whole conversation, so a parent shell must not turn that on.
# LOCALVOICE_UNDERNEATH is the optional thinker for search and harder answers;
# leave it in place when the caller set it or passed -Underneath.
Remove-Item Env:LOCALVOICE_AGENT -ErrorAction SilentlyContinue
Remove-Item Env:LOCALVOICE_ASR_SERVER -ErrorAction SilentlyContinue
Remove-Item Env:LOCALVOICE_LFM3_RESEARCH_SERVER -ErrorAction SilentlyContinue

$env:LOCALVOICE_JARVIS = if ($jarvisMode) { '1' } else { '0' }
$env:LOCALVOICE_TTS = if ($JarvisVoice) { 'piper' } else { 'lfm' }
# LFM's own voice does not force the tool path (the direct-audio path is the
# fast default). -Jarvis/-JarvisVoice must opt in explicitly or tools never run.
if ($jarvisMode) {
    $env:LOCALVOICE_JARVIS_TOOLS = '1'
} else {
    Remove-Item Env:LOCALVOICE_JARVIS_TOOLS -ErrorAction SilentlyContinue
    Remove-Item Env:LOCALVOICE_JARVIS_ASR -ErrorAction SilentlyContinue
    Remove-Item Env:LOCALVOICE_JARVIS_ROUTING -ErrorAction SilentlyContinue
}
# LFM3 /tts has no speaker conditioning. These are the closest supported
# controls: a male voice and British English, not a clone of the realtime voice.
$env:LOCALVOICE_VOICE = 'male'
$env:LOCALVOICE_TTS_LANG = 'en-gb'
# A fixed seed makes repeat /tts requests more consistent. An explicit caller
# seed still wins.
if (-not $env:LOCALVOICE_TTS_SEED) {
    $env:LOCALVOICE_TTS_SEED = '20261109'
}
if ($jarvisMode) {
    # app.py applies JARVIS_PROMPT itself in tools/ASR mode.
    Remove-Item Env:LOCALVOICE_CHAT_SYSTEM -ErrorAction SilentlyContinue
} elseif ($Heretic -or $Strong) {
    # Direct neutral prompt without mandatory butler persona
    $env:LOCALVOICE_CHAT_SYSTEM = 'Respond with interleaved text and audio. Answer appropriately to the question and context: provide rich, detailed answers and stories when requested, and concise answers when asked for quick facts. Follow the user''s instructions exactly.'
} else {
    Remove-Item Env:LOCALVOICE_CHAT_SYSTEM -ErrorAction SilentlyContinue
}
if (-not $env:LOCALVOICE_MAX_OUTPUT_TOKENS) {
    $env:LOCALVOICE_MAX_OUTPUT_TOKENS = '1024'
}
# Honor a caller-supplied environment for Piper/Kokoro packages. The fallback
# is the repository's dedicated Kokoro environment; the launcher itself still
# selects only LFM3 or Piper.
if (-not $env:LOCALVOICE_TTS_SITE) {
    $env:LOCALVOICE_TTS_SITE = "$repo\.venv-kokoro\Lib\site-packages"
}
$env:LOCALVOICE_PIPER_MODEL = "$repo\models\piper\en_GB-alan-medium.onnx"
# Optional paths for a direct `python src/app.py` launch. This launcher pins the
# voice to LFM or Piper and does not select Kokoro.
$env:LOCALVOICE_KOKORO_MODEL = "$repo\models\kokoro\kokoro-v1.0.onnx"
$env:LOCALVOICE_KOKORO_VOICES = "$repo\models\kokoro\voices-v1.0.bin"

if ($JarvisVoice) {
    $piperConfig = "$($env:LOCALVOICE_PIPER_MODEL).json"
    if (-not (Test-Path -LiteralPath $env:LOCALVOICE_PIPER_MODEL) -or
        -not (Test-Path -LiteralPath $piperConfig)) {
        throw "Piper voice model or config not found: $($env:LOCALVOICE_PIPER_MODEL) and $piperConfig"
    }
}

function Test-VoiceServer {
    try {
        $response = Invoke-WebRequest -UseBasicParsing -Uri $health -TimeoutSec 2
        return $response.StatusCode -eq 200
    } catch {
        return $false
    }
}

$outputs = Join-Path $repo 'outputs'
New-Item -ItemType Directory -Force -Path $outputs | Out-Null

$duplexLabel = if ($HalfDuplex) {
    'half duplex'
} else {
    'full duplex (downgrades if echo cancellation is weak)'
}
Write-Host "Voice mode: $modeLabel; duplex: $duplexLabel; server context: $ContextSize tokens."
if (-not $NoServer -and -not (Test-VoiceServer)) {
    Write-Host 'Starting the local LFM3-Omni-2B server...'
    # Quote the derived Linux path so checkouts with spaces still work.
    $wslArguments = "-d Ubuntu bash `"$wslLauncher`""
    $server = Start-Process -FilePath 'wsl' -ArgumentList $wslArguments `
      -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $outputs 'turnwave-server.log') `
      -RedirectStandardError (Join-Path $outputs 'turnwave-server.err')
    # A finished load of this Q4_K_M model reached "listening" at about 68s.
    # The first start returned at about 55s because the Windows wsl.exe handle
    # reported HasExited while the model was still loading. Keep polling
    # /health for a cold 4 GB load, and do not start a second server.
    $ready = $false
    $handleExited = $false
    $exitCode = $null
    $deadline = (Get-Date).AddSeconds(240)
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        if (Test-VoiceServer) { $ready = $true; break }
        if ($handleExited) { continue }
        $exited = $false
        try {
            $server.Refresh()
            $exited = [bool]$server.HasExited
        } catch {
            $exited = $false
        }
        if ($exited) {
            $handleExited = $true
            try { $exitCode = $server.ExitCode } catch { $exitCode = $null }
            Write-Host "Voice server process handle exited (code $exitCode) before /health. Still waiting for the voice server without starting another one."
        }
    }
    if (-not $ready) {
        $tail = ''
        $errPath = Join-Path $outputs 'turnwave-server.err'
        if (Test-Path -LiteralPath $errPath) {
            $lines = @(Get-Content -LiteralPath $errPath -Tail 12 -ErrorAction SilentlyContinue)
            if ($lines.Count) { $tail = ' ' + ($lines -join ' | ') }
        }
        $exitNote = ''
        if ($handleExited) { $exitNote = " Process handle exit code: $exitCode." }
        throw "The voice server did not become healthy.$exitNote See outputs\turnwave-server.err$tail"
    }
    Write-Host 'Voice server ready.'
} elseif (Test-VoiceServer) {
    if ($Heretic -or $Strong) {
        $expectedModel = $env:LOCALVOICE_LFM3_RESEARCH_MODEL
        $expectedProjector = $env:LOCALVOICE_LFM3_RESEARCH_PROJECTOR
    } else {
        $standardModelDir = if ($env:LOCALVOICE_LFM3_MODEL_DIR) {
            $env:LOCALVOICE_LFM3_MODEL_DIR.TrimEnd('/')
        } else {
            "$repo/models/LFM3-Omni-2B-GGUF"
        }
        $expectedModel = "$standardModelDir/LFM3-Omni-2B-Q4_K_M.gguf"
        $expectedProjector = "$standardModelDir/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
    }
    Push-Location $repo
    try {
        python -m benchmarks.live_server $env:LOCALVOICE_SERVER $expectedModel $expectedProjector
        if ($LASTEXITCODE -ne 0) {
            throw 'Cannot verify the selected model. Stop the existing server and restart the launcher.'
        }
    } finally {
        Pop-Location
    }
    Write-Host "Reusing the already-running voice server. Restart it to change model storage or apply $ContextSize context tokens."
} else {
    throw "No healthy voice server at $health. Start it before using -NoServer."
}

$gpu = & nvidia-smi --query-gpu=memory.used,memory.free,temperature.gpu --format=csv,noheader 2>$null
if ($gpu) {
    Write-Host ("GPU: " + $gpu)
    $free = [int](($gpu -split ',')[1].Trim() -replace ' MiB','')
    if ($free -lt 800) {
        Write-Warning 'Only a small amount of VRAM is free. Close other GPU apps if the conversation stutters.'
    }
}

Set-Location $repo
$uiPort = if ($env:LOCALVOICE_UI_PORT) { $env:LOCALVOICE_UI_PORT } else { '8100' }
$env:LOCALVOICE_UI_PORT = $uiPort
Write-Host "Turnwave UI: http://127.0.0.1:$uiPort/"
Write-Host 'Press Ctrl+C to stop the app. The voice server stays hot.'
python src/app.py
