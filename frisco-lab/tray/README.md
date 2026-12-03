# Basalt Tray

A small Windows notification-area icon for one local Basalt server: what it is doing, which model is in memory, and
start / stop to give the GPU and the RAM back. No console window ever opens.

| Icon | State |
| --- | --- |
| grey | server off |
| white | server on, no model in memory |
| amber | loading a model (percent when the server reports it) |
| green | model loaded, idle |
| blue | reading a prompt |
| violet | thinking |
| cyan | answering (tokens per second in the tooltip) |
| red | the tray hit an error (hover for the text) |

The tooltip and the first menu line say the same in words, e.g. `Basalt: sta rispondendo · gemma · 182 tok/s`.

Menu:

- **Carica modello**: one entry per router alias (`/v1/models`); the one in memory is marked.
- **Scarica modello**: `/v1/unload` for the loaded model: the server stays up, the VRAM and RAM are freed.
- **Ferma server**: unloads, then ends the start script, the router, the Python front end and every engine of this
  install (`<home>\bin\basalt.exe` only: engines run from build trees or benchmarks elsewhere are left alone). An
  engine that outlives its shell is killed.
- **Avvia server**: runs `<home>\start-basalt.ps1` in a hidden console (`CREATE_NO_WINDOW`, never `DETACHED_PROCESS`,
  which makes the shell run nothing). The server outlives the tray.
- **Apri console web**, **Apri log del server** (`<home>\ops\run\serve.log`), **Esci** (the server keeps running).

One instance only (a named mutex): starting it twice keeps one icon.

## Settings

`BASALT_HOME` / `BASALT_URL` in the environment, else `basalt_tray.json` beside the exe or the script:

```json
{"home": "C:\\basalt", "url": "http://127.0.0.1:8080", "start_script": "start-basalt.ps1"}
```

The API key comes from the Windows Credential Manager at run time (keyring service `basalt`, user `api-key`, the same
entry `start-basalt.ps1` reads). It is never written or shown. After a `401` the tray reads it again, once, so a
rotated key needs no tray restart (0.1.1). `/health` needs no key; `/status`, `/v1/models`,
`/v1/load` and `/v1/unload` use it.

## Run and build

```powershell
python -m venv .venv; .venv\Scripts\pip install -r requirements.txt pyinstaller
.venv\Scripts\pythonw.exe basalt_tray.py                 # no console: pythonw
.\build.ps1 -Python .venv\Scripts\python.exe -BasaltHome C:\basalt   # dist\BasaltTray.exe (windowed) + basalt_tray.json
```

Start it with Windows: put a shortcut to `BasaltTray.exe` in `shell:startup`.

## Tested (2026-12-03, Windows 11, the install this folder documents)

- `read_state` against the live server: `pronto · qwen-abliterated`, the five aliases, the loaded one.
- Stop → start with the tray's own functions: stop 14 s, 4 processes ended, none left; start: the server answered
  after 16 s, 5 processes, all without a window; then `qwen-abliterated` loaded again.
- The exe's PE subsystem is 2 (GUI); a second launch exits at once.
- 0.1.1: with a wrong key cached, `/v1/models` answered with the five aliases (401, key read again, 200).
- Not tested: clicking the menu entries by hand (the functions behind them were tested as above).
