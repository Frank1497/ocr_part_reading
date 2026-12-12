# Installs a Baumer neoAPI Windows wheel into the PartReading runtime.
# The GigE filter driver is a separate installer from the Baumer GAPI SDK page.
# Baumer's site was not serving downloads when this bench was added.

$ErrorActionPreference = "Stop"
$runtime = "C:\Users\frank\PartReading\runtime\python.exe"
$vendor = Join-Path $PSScriptRoot "vendor"
if (-not (Test-Path $runtime)) {
    Write-Host "The PartReading runtime was not found at $runtime"
    exit 1
}
$wheel = Get-ChildItem -Path $vendor -Filter "*.whl" -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $wheel) {
    Write-Host "The Baumer neoAPI wheel is not in $vendor"
    Write-Host "Download Baumer neoAPI Python for Windows x64, unzip it, and put the .whl in that folder."
    Write-Host "Then run this script again. Install the Baumer GAPI SDK as well so the GigE driver is present."
    exit 1
}
& $runtime -m pip install --upgrade $wheel.FullName
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $runtime -c "import neoapi; print('neoapi ok')"
