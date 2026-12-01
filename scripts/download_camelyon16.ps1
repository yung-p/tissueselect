<#
.SYNOPSIS
    Download CAMELYON16 (CC0) from the AWS open-data bucket, resuming after any interruption.

.DESCRIPTION
    Lists the bucket, compares it with what is on disk, and downloads only files that are missing
    or incomplete: slides, tumour masks, annotations, tissue masks and the official test labels.
    Partial files are resumed (curl -C -). Failed files are retried in further passes. If the
    window, network or machine goes down, run the script again: it carries on where it stopped.

    Order: small files first, then slides by group in the order of -Groups.
    Total for all 399 slides is about 760 GB.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\download_camelyon16.ps1 -DryRun
    powershell -ExecutionPolicy Bypass -File scripts\download_camelyon16.ps1
    powershell -ExecutionPolicy Bypass -File scripts\download_camelyon16.ps1 -Groups tumor,test -Verify
#>
param(
    [string]   $Root      = 'D:\public_data\camelyon16',
    [string[]] $Groups    = @('tumor', 'test', 'normal'),
    [int]      $MaxPasses = 20,       # retry passes over files that are still missing
    [int]      $WaitSec   = 60,       # pause between passes
    [int]      $SpareGB   = 50,       # stop if the drive would end up with less free space than this
    [switch]   $DryRun,               # only show what would be downloaded
    [switch]   $Verify                # check MD5s against checksums.md5 when done
)

$ErrorActionPreference = 'Stop'
# With powershell -File, "-Groups tumor,test" arrives as one string; split it.
$Groups  = @($Groups -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
$Base    ='https://camelyon-dataset.s3.amazonaws.com'
$Folders = @('masks', 'annotations', 'background_tissue', 'evaluation', 'images')
New-Item -ItemType Directory -Force $Root | Out-Null
$Log = Join-Path $Root 'download.log'

function Write-Log([string] $Message) {
    $line = '{0:yyyy-MM-dd HH:mm:ss}  {1}' -f (Get-Date), $Message
    Write-Host $line
    Add-Content -Path $Log -Value $line
}

function Get-S3Files([string] $Prefix) {
    # S3 list-objects-v2, following continuation tokens. Retries, since this runs on flaky links too.
    $files = @(); $token = $null
    do {
        $url = "$Base/?list-type=2&prefix=$Prefix"
        if ($token) { $url += '&continuation-token=' + [uri]::EscapeDataString($token) }
        $xml = $null
        for ($try = 1; $try -le 5 -and -not $xml; $try++) {
            try { [xml] $xml = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 120 $url).Content }
            catch { Write-Log "listing $Prefix failed (try $try): $($_.Exception.Message)"; Start-Sleep -Seconds (10 * $try) }
        }
        if (-not $xml) { throw "Could not list $Prefix" }
        $files += $xml.ListBucketResult.Contents | Where-Object { -not $_.Key.EndsWith('/') } |
            ForEach-Object { [pscustomobject] @{ Key = $_.Key; Size = [int64] $_.Size } }
        $token = $xml.ListBucketResult.NextContinuationToken
    } while ($token)
    $files
}

function Get-Todo {
    # Every wanted file that is absent or smaller than in the bucket, small files first.
    $todo = foreach ($folder in $Folders) {
        foreach ($f in Get-S3Files "CAMELYON16/$folder/") {
            $name  = Split-Path $f.Key -Leaf
            $group = ($name -split '_')[0]
            if ($folder -ne 'evaluation' -and $Groups -notcontains $group) { continue }
            $dest = Join-Path (Join-Path $Root $folder) $name
            if ((Test-Path $dest) -and ((Get-Item $dest).Length -eq $f.Size)) { continue }
            $rank = 0
            if ($folder -eq 'images') { $rank = 1 + [array]::IndexOf($Groups, $group) }
            [pscustomobject] @{ Key = $f.Key; Size = $f.Size; Dest = $dest; Rank = $rank }
        }
    }
    @($todo | Sort-Object Rank, Key)
}

foreach ($doc in 'README.md', 'license.txt', 'checksums.md5') {
    $dest = Join-Path $Root $doc
    if (-not (Test-Path $dest)) { curl.exe -s -S -L --fail --retry 5 -o $dest "$Base/CAMELYON16/$doc" }
}

$todo = Get-Todo
$needGB = ($todo | Measure-Object Size -Sum).Sum / 1GB
$drive  = (Get-Item $Root).PSDrive
Write-Log ('{0} files to download, {1:N1} GB; {2:N0} GB free on {3}:' -f $todo.Count, $needGB, ($drive.Free / 1GB), $drive.Name)
$todo | Group-Object { Split-Path (Split-Path $_.Dest) -Leaf } | ForEach-Object {
    Write-Log ('  {0}: {1} files, {2:N1} GB' -f $_.Name, $_.Count, (($_.Group | Measure-Object Size -Sum).Sum / 1GB))
}
if ($DryRun) { Write-Log 'Dry run: nothing downloaded.'; return }
if ($needGB -gt ($drive.Free / 1GB) - $SpareGB) { throw "Not enough free space (keeping $SpareGB GB spare)." }

for ($pass = 1; $pass -le $MaxPasses -and $todo.Count -gt 0; $pass++) {
    Write-Log ('Pass {0}: {1} files, {2:N1} GB' -f $pass, $todo.Count, (($todo | Measure-Object Size -Sum).Sum / 1GB))
    $i = 0; $doneGB = 0; $passGB = ($todo | Measure-Object Size -Sum).Sum / 1GB
    foreach ($f in $todo) {
        $i++
        New-Item -ItemType Directory -Force (Split-Path $f.Dest) | Out-Null
        Write-Host ('[{0}/{1}] {2}  ({3:N2} GB, {4:N0} of {5:N0} GB this pass)' -f $i, $todo.Count, $f.Key, ($f.Size / 1GB), $doneGB, $passGB)
        curl.exe -L --fail --retry 5 --retry-delay 10 --connect-timeout 30 --speed-limit 10000 --speed-time 120 `
            -C - -s -S -o $f.Dest "$Base/$($f.Key)"
        # 33 = server cannot resume because the file is already complete; anything else is retried next pass.
        if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne 33) { Write-Log "failed: $($f.Key) (curl exit $LASTEXITCODE)" }
        $doneGB += $f.Size / 1GB
    }
    $todo = Get-Todo
    if ($todo.Count -gt 0 -and $pass -lt $MaxPasses) {
        Write-Log "$($todo.Count) files still missing or incomplete; next pass in $WaitSec s"
        Start-Sleep -Seconds $WaitSec
    }
}

if ($todo.Count -gt 0) { Write-Log "Stopped with $($todo.Count) files incomplete. Run the script again to resume."; exit 1 }
Write-Log 'All files downloaded.'

if ($Verify) {
    Write-Log 'Checking MD5s (reads every file; this takes a while)...'
    $expected = @{}
    Get-Content (Join-Path $Root 'checksums.md5') | ForEach-Object {
        $hash, $path = $_ -split '\s+\*?', 2
        $expected[$path.TrimStart('*')] = $hash.ToUpper()
    }
    $bad = 0; $n = 0
    foreach ($folder in 'images', 'masks', 'annotations') {
        foreach ($file in Get-ChildItem (Join-Path $Root $folder) -File) {
            $rel = "$folder/$($file.Name)"
            if (-not $expected.ContainsKey($rel)) { continue }
            $n++
            if ((Get-FileHash $file.FullName -Algorithm MD5).Hash -ne $expected[$rel]) {
                Write-Log "MD5 mismatch, deleting so the next run fetches it again: $rel"
                Remove-Item $file.FullName
                $bad++
            }
        }
    }
    Write-Log "MD5: $n files checked, $bad bad"
    if ($bad -gt 0) { Write-Log 'Run the script again to re-download the bad files.'; exit 1 }
}
