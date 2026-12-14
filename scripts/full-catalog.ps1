param(
    [switch]$BuildVectors,
    [switch]$ReplayGateway,
    [string]$GpuPython = "data/processed/gpu/Scripts/python.exe"
)
$ErrorActionPreference = "Stop"
Push-Location (Resolve-Path (Join-Path $PSScriptRoot "../.."))
try {
    . ./scripts/activate-dev.ps1
    $env:PYTHONUTF8 = "1"
    $root = "data/processed/v4"
    $index = "$root/catalog-v2.db"
    $vectors = "data/processed/vectors"
    $models = @("data/raw/bge-small-en-v1.5", "data/raw/multilingual")
    function Invoke-RankModule([string]$Module, [string[]]$Options) {
        python -m $Module @Options
        if ($LASTEXITCODE -ne 0) { throw "Failed $Module" }
    }
    if ($BuildVectors) {
        & $GpuPython AisleRank/src/aislerank/data/vector_build.py $index $vectors @models
        if ($LASTEXITCODE -ne 0) { throw "Vector build failed" }
        Invoke-RankModule "aislerank.data.vector_index" (@($index,$vectors) + $models)
        Invoke-RankModule "aislerank.data.title_channels" @($index,$vectors,"data/processed/esci/towers.pt")
    }
    Invoke-RankModule "aislerank.evaluation.chinese"
    Invoke-RankModule "aislerank.ranking.catalog_rank"
    Invoke-RankModule "aislerank.ranking.group_rank"
    Invoke-RankModule "aislerank.evaluation.channel_budget"
    Invoke-RankModule "aislerank.evaluation.catalog_compare" @("--towers","--out","$root/speed")
    Invoke-RankModule "aislerank.evaluation.vector_holdout"
    Invoke-RankModule "aislerank.evaluation.segments"
    Invoke-RankModule "aislerank.evaluation.neighbor_holdout" @($index,"$root/reviews.parquet","--vectors",$vectors)
    if ($ReplayGateway) { Invoke-RankModule "aislerank.evaluation.load_matrix" }
    Invoke-RankModule "aislerank.evaluation.catalog_report"
    Invoke-RankModule "aislerank.evaluation.optimization"
} finally {
    Pop-Location
}
