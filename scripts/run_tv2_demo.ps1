$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$env:PYTHONPATH = Join-Path $root "src"
python -m pytest -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m sage_uav.tv2_cli refine --input demo/tv2/label_cases.json --out experiments/B1/demo_run --mode all
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python -m sage_uav.tv2_cli mix --input demo/tv2/mix_manifest.json --out experiments/B2/demo_run --mode all --epochs 6 --steps 10 --batch-size 4 --seed 42 --demo
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
