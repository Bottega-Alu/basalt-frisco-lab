# Avvia Basalt (router: qwen, qwen-abliterated) su 0.0.0.0:8080 — scrive da solo ops/run/serve.log (append)
# In background: Start-Process pwsh -ArgumentList '-NoProfile','-File','C:\PROJECTS\basalt\start-basalt.ps1' -WindowStyle Hidden
# CUDA 13 runtime (cudart/cuBLAS) arriva dai wheel nvidia-* nel .venv: niente CUDA Toolkit di sistema.
# API key: Windows Credential Manager (servizio "basalt", utente "api-key"), letta via keyring; mai in un file.
# Rete: la porta 8080 è aperta dal firewall solo verso il NAS (regola "Basalt 8080 da <nas-host>").
$root = $PSScriptRoot
$cuda = Join-Path $root '.venv\Lib\site-packages\nvidia\cu13\bin\x86_64'
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path (Join-Path $cuda 'cudart64_13.dll'))) {
    Write-Error "CUDA 13 runtime mancante: .venv\Scripts\pip install nvidia-cuda-runtime nvidia-cublas"; exit 2
}
$key = & $py -I -c "import keyring; k = keyring.get_password('basalt', 'api-key'); print(k or '')"
if (-not $key) {
    Write-Error "API key assente nel Credential Manager (servizio 'basalt', utente 'api-key'): rifiuto di servire la rete senza chiave"; exit 3
}
# la chiave passa al server per ambiente, non per argomento: niente chiave nelle command line (serve/server.py la toglie
# dall'ambiente appena letta, gli engine non la ereditano)
$env:BASALT_API_KEY = $key
Remove-Variable key
$env:PATH = "$cuda;$env:PATH"
Set-Location $root
# Privacy: gli embedding delle immagini restano in %TEMP%\basalt-vision-* se il server muore senza uscita pulita
# (kill forzato): all'avvio nessun server è vivo, quindi si cancellano tutte.
Get-ChildItem $env:TEMP -Directory -Filter 'basalt-vision-*' -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -Confirm:$false -ErrorAction SilentlyContinue
# Log in append con timestamp per riga (statistiche: ops\stats\serve_stats.py); un marker per ogni avvio.
$log = Join-Path $root 'ops\run\serve.log'
"===== start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') =====" | Add-Content -Path $log -Encoding utf8
& (Join-Path $root 'bin\basalt.exe') serve --config (Join-Path $root 'basalt_config.json') --python $py @args 2>&1 |
    ForEach-Object { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $_" } |
    Tee-Object -FilePath $log -Append
exit $LASTEXITCODE
