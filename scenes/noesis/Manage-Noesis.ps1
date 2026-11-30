param([ValidateSet('start','stop','reload')][string]$Action='start')

$ErrorActionPreference = 'Stop'
$configFile = Join-Path $PSScriptRoot 'noesis.local.json'
if (!(Test-Path -LiteralPath $configFile)) { throw "Create $configFile from noesis.example.json." }
$config = Get-Content -LiteralPath $configFile -Raw -Encoding utf8 | ConvertFrom-Json
$runtime = Join-Path $PSScriptRoot '.noesis'
$script = Join-Path $PSScriptRoot 'noesis_course.py'
New-Item -ItemType Directory -Path $runtime -Force | Out-Null
$processFile = Join-Path $runtime 'process.json'
$mutex = [Threading.Mutex]::new($false, 'Local\NextVEPNoesisSimulator')
if (!$mutex.WaitOne(30000)) { throw 'Another Noesis operation is in progress.' }

try {
    if (Test-Path -LiteralPath $processFile) {
        $saved = Get-Content -LiteralPath $processFile -Raw | ConvertFrom-Json
        $running = Get-Process -Id $saved.Id -ErrorAction SilentlyContinue
        if ($running -and $running.StartTime.ToUniversalTime().Ticks.ToString() -eq $saved.Ticks) {
            if ($Action -eq 'start') { return }
            Stop-Process -Id $running.Id
            Wait-Process -Id $running.Id -Timeout 8 -ErrorAction SilentlyContinue
        }
    }
    if ($Action -eq 'stop') { return }

    $python = Get-Item -LiteralPath $config.python
    $env:NEXTVEP_NOESIS_COURSE = (Resolve-Path -LiteralPath $config.course).Path
    $env:NEXTVEP_NOESIS_MODELS = (Resolve-Path -LiteralPath $config.models).Path
    $env:TMP = $runtime
    $env:TEMP = $runtime
    $teamPort = [int]$config.gatewayPort
    $videoPort = [int]$config.videoPort
    if ($teamPort -lt 1024 -or $teamPort -gt 65533 -or $videoPort -lt 1024 -or $videoPort -gt 65535) {
        throw 'Invalid Noesis port in noesis.local.json.'
    }
    $stderr = Join-Path $runtime 'simulator.error.log'
    $stdout = Join-Path $runtime 'simulator.log'
    $process = Start-Process -FilePath $python.FullName -ArgumentList @(
        '-X','utf8','-B','-u',('"' + $script + '"'),'--port',$teamPort,'--video-port',$videoPort
    ) -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru

    $url = "http://127.0.0.1:$videoPort/health"
    for ($i = 0; $i -lt 50; $i++) {
        $process.Refresh()
        if ($process.HasExited) { throw "Noesis exited. See $stderr" }
        $health = $null
        try { $health = Invoke-RestMethod -Uri $url -TimeoutSec 1 } catch {}
        if ($health.service -eq 'robodog-noesis' -and $health.frames -gt 0) {
            $worker = Get-CimInstance Win32_Process -Filter "ProcessId=$($health.pid)"
            if ($worker.ProcessId -ne $process.Id -and $worker.ParentProcessId -ne $process.Id) {
                throw 'The configured video port is already being used.'
            }
            $owner = Get-Process -Id $health.pid
            @{Id=$owner.Id; Ticks=$owner.StartTime.ToUniversalTime().Ticks.ToString()} |
                ConvertTo-Json | Set-Content -LiteralPath $processFile -Encoding utf8
            return
        }
        Start-Sleep -Milliseconds 200
    }
    foreach ($child in Get-CimInstance Win32_Process -Filter "ParentProcessId=$($process.Id)") {
        if ($child.CommandLine -match 'noesis_course\.py') {
            Stop-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
        }
    }
    Stop-Process -Id $process.Id -ErrorAction SilentlyContinue
    throw "Noesis camera did not become ready. See $stderr"
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
