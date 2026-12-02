$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Push-Location $Root
try {
    if (-not (Test-Path (Join-Path $Root "assets\voicetrain.ico"))) {
        python scripts\generate_icons.py
    }

    if (Test-Path (Join-Path $Root "build")) {
        Remove-Item -Recurse -Force (Join-Path $Root "build")
    }

    python -m PyInstaller VoiceTrain.spec --noconfirm --clean

    $ExePath = Join-Path $Root "dist\VoiceTrain.exe"
    if (-not (Test-Path $ExePath)) {
        throw "Expected executable not found at $ExePath"
    }

    $SmokeJson = Join-Path $env:TEMP "voicetrain_win_smoke.json"
    if (Test-Path $SmokeJson) {
        Remove-Item -Force $SmokeJson
    }

    $proc = Start-Process -FilePath $ExePath -ArgumentList @("--diagnostic-smoke", $SmokeJson) -Wait -PassThru -NoNewWindow
    if ($proc.ExitCode -ne 0) {
        throw "Smoke test exited with code $($proc.ExitCode)"
    }

    $report = Get-Content $SmokeJson -Raw | ConvertFrom-Json
    if ($report.status -ne "passed") {
        throw "Smoke test status was '$($report.status)' instead of 'passed'"
    }

    Write-Host "Windows build verified: $ExePath ($((Get-Item $ExePath).Length) bytes)"
}
finally {
    Pop-Location
}
