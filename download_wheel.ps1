param(
    [string]$Url = 'https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp312-cp312-win_amd64.whl',
    [long]$Total = 2532302369,
    [string]$OutFile = 'torch-2.6.0+cu124-cp312-cp312-win_amd64.whl',
    [int]$ChunkMB = 96,
    [int]$Parallel = 8
)
# Chunked parallel HTTP range downloader. download.pytorch.org throttles a single
# connection to ~1.8 MB/s from mainland China; 8 parallel range requests reach
# ~4-8 MB/s. Verifies each chunk's size and concatenates them in order.
$ErrorActionPreference = 'Stop'
$chunk = [long]$ChunkMB * 1MB
$base = Split-Path $OutFile
$dir = Join-Path $base ('parts_' + [IO.Path]::GetFileNameWithoutExtension($OutFile).Replace('+', '_'))
if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
New-Item -ItemType Directory -Force $dir | Out-Null
$ranges = @()
for ($s = 0; $s -lt $Total; $s += $chunk) {
    $e = [Math]::Min([long]($s + $chunk - 1), [long]($Total - 1))
    $ranges += , @($s, $e)
}
Write-Host ("chunks: " + $ranges.Count)

for ($i = 0; $i -lt $ranges.Count; $i += $Parallel) {
    $wave = @()
    for ($j = $i; $j -lt [Math]::Min($i + $Parallel, $ranges.Count); $j++) {
        $s = $ranges[$j][0]
        $e = $ranges[$j][1]
        $out = Join-Path $dir ("part_{0:D3}.bin" -f $j)
        $cargs = @('-sSL', '--connect-timeout', '20', '--max-time', '900', '-r', "$s-$e", $Url, '-o', $out)
        $wave += Start-Process -FilePath 'curl.exe' -ArgumentList $cargs -NoNewWindow -PassThru
    }
    $wave | Wait-Process -ErrorAction SilentlyContinue
    foreach ($p in $wave) { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
    Write-Host ("wave done, next chunk index: " + ($i + $Parallel))
}

for ($j = 0; $j -lt $ranges.Count; $j++) {
    $out = Join-Path $dir ("part_{0:D3}.bin" -f $j)
    $want = $ranges[$j][1] - $ranges[$j][0] + 1
    if (-not (Test-Path $out) -or (Get-Item $out).Length -ne $want) {
        for ($t = 0; $t -lt 3; $t++) {
            if (Test-Path $out) { Remove-Item $out -Force }
            curl.exe -sSL --connect-timeout 20 --max-time 900 -r ("{0}-{1}" -f $ranges[$j][0], $ranges[$j][1]) $Url -o $out
            if ((Test-Path $out) -and (Get-Item $out).Length -eq $want) { break }
        }
    }
}

$bad = @()
for ($j = 0; $j -lt $ranges.Count; $j++) {
    $out = Join-Path $dir ("part_{0:D3}.bin" -f $j)
    $want = $ranges[$j][1] - $ranges[$j][0] + 1
    if (-not (Test-Path $out) -or (Get-Item $out).Length -ne $want) { $bad += $j }
}
if ($bad.Count -gt 0) {
    Write-Host ("FAILED chunks: " + ($bad -join ','))
    exit 1
}

$fs = [IO.File]::Create($OutFile)
try {
    foreach ($part in (Get-ChildItem $dir -Filter 'part_*.bin' | Sort-Object Name)) {
        $in = [IO.File]::OpenRead($part.FullName)
        try { $in.CopyTo($fs) } finally { $in.Close() }
    }
} finally { $fs.Close() }

$len = (Get-Item $OutFile).Length
Write-Host ("output size: " + $len + " expected: " + $Total)
if ($len -ne $Total) { exit 2 }
Write-Host 'DOWNLOAD OK'
