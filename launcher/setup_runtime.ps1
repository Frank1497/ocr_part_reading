$ErrorActionPreference = "Stop"
$root = "C:\Users\frank\PartReading"
$rt = Join-Path $root "runtime"
New-Item -ItemType Directory -Force -Path $rt | Out-Null
$zip = Join-Path $env:TEMP "python-3.11.9-embed-amd64.zip"
if (-not (Test-Path (Join-Path $rt "python.exe"))) {
  Write-Output "downloading python"
  Invoke-WebRequest -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip" -OutFile $zip
  Expand-Archive -Force -Path $zip -DestinationPath $rt
}
$pth = Get-ChildItem $rt -Filter "python*._pth" | Select-Object -First 1
@(
  "python311.zip",
  ".",
  "Lib\site-packages",
  "import site"
) | Set-Content -Path $pth.FullName -Encoding ASCII
New-Item -ItemType Directory -Force -Path (Join-Path $rt "Lib\site-packages") | Out-Null
$py = Join-Path $rt "python.exe"
$getPip = Join-Path $rt "get-pip.py"
if (-not (Test-Path (Join-Path $rt "Lib\site-packages\pip"))) {
  Write-Output "installing pip"
  Invoke-WebRequest -Uri "https://bootstrap.pypa.io/get-pip.py" -OutFile $getPip
  & $py $getPip
}
Write-Output "installing paddle"
& $py -m pip install --disable-pip-version-check paddlepaddle==3.2.0 "paddleocr==3.7.0" pillow
& $py -c "import paddle, paddleocr, PIL; print('ok', paddle.__version__)"
Write-Output "setup done"
