# Overnight Sentinel-2 download for the Metsaregister 2022+ stands.
# Restarts the downloader after errors and resumes from its checkpoints.
# Run from the repository root:  powershell -ExecutionPolicy Bypass -File run_metsaregister_2022_download.ps1
$ErrorActionPreference = "Continue"
$env:PYTHONUNBUFFERED = "1"
$python = "C:\Users\ADMIN\Documents\GitHub\TreeSpecies\.venv\Scripts\python.exe"
$gpkg = "C:\Users\ADMIN\Documents\GitHub\TreeSpecies\data\processed\Metsaregister_2022_valid_unique.gpkg"
$out = "aws_metsaregister_2022"
$log = "aws_metsaregister_2022.log"

for ($attempt = 1; $attempt -le 20; $attempt++) {
    # After the first start, resume against the coverage snapshot the run began with,
    # so a git pull of the team coverage file cannot block resuming.
    $coverage = "data\intermediate\sentinel2_10day_timeseries_coverage.csv"
    if (Test-Path "$out\coverage_input.csv") { $coverage = "$out\coverage_input.csv" }
    "=== attempt $attempt  $(Get-Date -Format s)  coverage: $coverage" | Tee-Object -FilePath $log -Append
    & $python scripts/download_sentinel2_aws.py --gpkg $gpkg --id-col id --coverage-file $coverage `
        --next 800000 --workers 6 --output-dir $out 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if (Select-String -Path $log -Pattern "All selected groups complete" -Quiet) { break }
    Start-Sleep -Seconds 60
}
