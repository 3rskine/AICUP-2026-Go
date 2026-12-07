param(
    [string]$Repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..\..')).Path,
    [string]$Out = (Join-Path $PSScriptRoot '..\..\data\T-010-t2-hsl-finetune\t011_bundle.tar.gz')
)
$ErrorActionPreference = 'Stop'
$Repo = (Resolve-Path $Repo).Path
$Out = [System.IO.Path]::GetFullPath($Out)
$dataRoot = [System.IO.Path]::GetFullPath((Join-Path $Repo 'members\3rskine\data\T-010-t2-hsl-finetune'))
if (-not $Out.StartsWith($dataRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Bundle output must stay under ignored ticket data directory: $dataRoot"
}
New-Item -ItemType Directory -Force -Path (Split-Path $Out) | Out-Null
$stage = Join-Path $env:TEMP ("t011_bundle_" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    Copy-Item (Join-Path $PSScriptRoot 'prep_data.py') $stage
    Copy-Item (Join-Path $PSScriptRoot 'train_remote.py') $stage
    Copy-Item (Join-Path $PSScriptRoot 'run_remote.sh') $stage
    $prep = Join-Path $dataRoot 'prep'
    if (-not (Test-Path $prep)) { throw "Prepared data missing: $prep. Run prep_data.py first." }
    Copy-Item $prep (Join-Path $stage 'prep') -Recurse
    New-Item -ItemType Directory -Force -Path (Join-Path $stage 'tools'), (Join-Path $stage 'shared\splits') | Out-Null
    Copy-Item (Join-Path $Repo 'tools\check_contract.py') (Join-Path $stage 'tools')
    Copy-Item (Join-Path $Repo 'tools\score_t2.py') (Join-Path $stage 'tools')
    $gpuScorer = Join-Path $Repo 'members\3rskine\code\T-019-gpu-judge\score_t2_gpu.py'
    if (Test-Path $gpuScorer) { Copy-Item $gpuScorer (Join-Path $stage 'tools\score_t2_gpu.py') }
    else { Write-Warning 'Approved score_t2_gpu.py is absent; remote scoring will stop until it is supplied.' }
    Copy-Item (Join-Path $Repo 'shared\t2_pool') (Join-Path $stage 'shared\t2_pool') -Recurse
    Copy-Item (Join-Path $Repo 'shared\splits\fold_assignment_v1.json') (Join-Path $stage 'shared\splits')
    Copy-Item (Join-Path $Repo 'shared\splits\t2_fold7_questions_slim.json') (Join-Path $stage 'shared\splits')
    & tar.exe -czf $Out -C $stage .
    if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }
    $item = Get-Item $Out
    Write-Output ("bundle={0} size_bytes={1} size_mib={2:N2}" -f $item.FullName, $item.Length, ($item.Length / 1MB))
}
finally {
    $resolvedStage = [System.IO.Path]::GetFullPath($stage)
    $resolvedTemp = [System.IO.Path]::GetFullPath($env:TEMP).TrimEnd('\') + '\'
    if ($resolvedStage.StartsWith($resolvedTemp, [System.StringComparison]::OrdinalIgnoreCase)) {
        Remove-Item -LiteralPath $resolvedStage -Recurse -Force
    }
}
