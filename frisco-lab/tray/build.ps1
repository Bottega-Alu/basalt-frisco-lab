# Builds the windowed BasaltTray.exe (no console window) with PyInstaller, from a venv with requirements.txt.
# Usage: .\build.ps1 [-Python <venv>\Scripts\python.exe] [-BasaltHome C:\path\to\basalt]
#   -BasaltHome writes dist\basalt_tray.json beside the exe ({"home": ..., "url": "http://127.0.0.1:8080"}).
param([string]$Python = "python", [string]$BasaltHome = "")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
& $Python -c "import basalt_tray as t; t.icon_image('ready', 256).save('basalt.ico', sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(256,256)])"
& $Python -m PyInstaller --noconfirm --clean --onefile --windowed --name BasaltTray --icon basalt.ico `
    --hidden-import keyring.backends.Windows --hidden-import pystray._win32 basalt_tray.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($BasaltHome) {
    @{ home = $BasaltHome; url = "http://127.0.0.1:8080" } | ConvertTo-Json | Set-Content -Encoding utf8 dist\basalt_tray.json
}
Get-Item dist\BasaltTray.exe | Select-Object Name, Length, LastWriteTime
