param(
    [string] $EditorSample = "../HeightMapEditor/outputs/rivertest_small",
    [string] $OutputRoot = "local/benchmarks",
    [switch] $SkipLarge,
    [switch] $SkipWindow
)

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    cargo build --locked --release --example make_fixture --bin hmv
    if ($LASTEXITCODE -ne 0) { throw 'Release build failed.' }
    $stamp = (Get-Date -Format 'yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0,6)
    $run = (New-Item -ItemType Directory -Force (Join-Path $OutputRoot $stamp)).FullName
    $hmv = (Resolve-Path 'target/release/hmv.exe').Path
    $fixture = (Resolve-Path 'target/release/examples/make_fixture.exe').Path

    function Invoke-Measured([string] $Program, [string[]] $ArgumentList) {
        $info = New-Object Diagnostics.ProcessStartInfo
        $info.FileName = $Program
        $info.Arguments = ($ArgumentList | ForEach-Object {
            # Windows argv escaping: double backslashes preceding a quote or the final quote.
            '"' + ($_ -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
        }) -join ' '
        $info.WorkingDirectory = $PWD.Path
        $info.UseShellExecute = $false
        $info.CreateNoWindow = $true
        $info.RedirectStandardOutput = $true
        $info.RedirectStandardError = $true
        $watch = [Diagnostics.Stopwatch]::StartNew()
        $process = [Diagnostics.Process]::Start($info)
        try {
            $stdout = $process.StandardOutput.ReadToEndAsync()
            $stderr = $process.StandardError.ReadToEndAsync()
            $peak = 0L
            while (-not $process.HasExited) {
                try {
                    $process.Refresh()
                    $peak = [Math]::Max($peak,$process.PeakWorkingSet64)
                } catch [InvalidOperationException] {}
                if ($process.WaitForExit(20)) { break }
            }
            $watch.Stop()
            if ($stderr.Result) { Write-Host $stderr.Result.TrimEnd() }
            if ($process.ExitCode -ne 0) { throw "$Program exited $($process.ExitCode): $($stdout.Result)" }
            [ordered]@{ elapsed_ms = $watch.Elapsed.TotalMilliseconds; peak_working_set_bytes = $peak; stdout = $stdout.Result }
        } finally {
            $process.Dispose()
        }
    }

    function Read-Result($Measurement) {
        $data = $Measurement.stdout | ConvertFrom-Json
        if (-not $data.ok) { throw "hmv did not return a successful result: $($Measurement.stdout)" }
        $Measurement.Remove('stdout')
        $data.result
    }

    function Measure-Terrain([string] $Name, [string] $Height, [string] $Mask,
        [string] $Rect, [string] $KnownPixel, [int] $Distance, [int] $Pitch) {
        $folder = (New-Item -ItemType Directory (Join-Path $run $Name)).FullName
        $cache = Join-Path $folder 'cache'
        $capture = Join-Path $folder 'detail.png'
        $scene = Join-Path $folder 'detail.json'
        $prepare = Invoke-Measured $hmv @('prepare','--height',$Height,'--mask',"river=$Mask",'--out',$cache,'--json')
        $info = Read-Result $prepare
        $regionRun = Invoke-Measured $hmv @('region',$cache,'--rect',$Rect,'--mask','river','--json')
        $region = Read-Result $regionRun
        $pixel = if ($KnownPixel) { $KnownPixel } else { $region.masks[0].steepest_matching_pixel -join ',' }
        if (-not $pixel) { throw "No matching river pixels in $Name $Rect." }
        $probeRun = Invoke-Measured $hmv @('probe',$cache,'--pixel',$pixel,'--json')
        $probe = Read-Result $probeRun
        if (-not $probe.masks[0].matches) { throw "$Name pixel $pixel is not exact water." }
        $render = Invoke-Measured $hmv @('render',$cache,'--at',$pixel,'--distance-m',"$Distance",
            "--pitch-deg=$Pitch",'--yaw-deg','35','--size','1280x720','--out',$capture,'--save-scene',$scene,'--json')
        $captureResult = Read-Result $render
        if (-not $captureResult.lod.settled -or -not $captureResult.lod.tiles_by_level.PSObject.Properties['0']) {
            throw "$Name did not produce a settled full-detail close-up."
        }
        $warm = $null
        if (-not $SkipWindow) {
            $flight = Join-Path $folder 'flight.json'
            $view = Invoke-Measured $hmv @('view','--scene',$scene,'--benchmark-json',$flight,'--json')
            $null = Read-Result $view
            $warm = [ordered]@{ run = $view; terrain = (Get-Content -Raw -LiteralPath $flight | ConvertFrom-Json) }
        }
        [ordered]@{
            dimensions = @($info.width,$info.height)
            source_bytes = $info.height_source.bytes + $info.layers[0].source.bytes
            cache_bytes = (Get-ChildItem -LiteralPath $cache -File -Recurse | Measure-Object Length -Sum).Sum
            prepare = $prepare; region = $region; probe = $probe; capture = $captureResult
            render_run = $render; window = $warm
        }
    }

    $realHeight = (Resolve-Path (Join-Path $EditorSample 'river_height.png')).Path
    $realMask = (Resolve-Path (Join-Path $EditorSample 'river_mask.png')).Path
    $real = Measure-Terrain 'editor' $realHeight $realMask '0,0,8193,8193' '' 1500 -55
    $large = $null
    if (-not $SkipLarge) {
        $inputDir = Join-Path $run 'generated-inputs'
        $generated = Invoke-Measured $fixture @($inputDir,'20001','20003')
        Write-Host $generated.stdout.TrimEnd()
        $largeHeight = Join-Path $inputDir 'height.png'
        $largeMask = Join-Path $inputDir 'river.png'
        $large = Measure-Terrain 'generated' $largeHeight $largeMask '15998,9998,16005,10005' '16001,10001' 175 -90
    }
    $system = Get-CimInstance Win32_ComputerSystem
    $report = [ordered]@{
        measured_at = [DateTimeOffset]::Now.ToString('o')
        cpu = @(Get-CimInstance Win32_Processor | Select-Object -ExpandProperty Name)
        ram_bytes = $system.TotalPhysicalMemory
        gpu = @(Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion)
        disks = @(Get-PhysicalDisk -ErrorAction SilentlyContinue | Select-Object FriendlyName,MediaType,BusType)
        real = $real; generated = $large
    }
    $reportPath = Join-Path $run 'results.json'
    $report | ConvertTo-Json -Depth 20 | Set-Content -Encoding UTF8 -LiteralPath $reportPath
    Write-Host "Results: $reportPath"
} finally {
    Pop-Location
}
