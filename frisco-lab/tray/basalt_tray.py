"""Basalt Tray: a Windows notification-area icon for one local Basalt server.

What it shows (icon colour + tooltip + first menu line), polled every second:
  grey    server off (nothing answers on the URL)
  white   server on, no model in memory
  amber   loading a model (with the percent when the server reports it)
  green   model loaded, idle
  blue    reading a prompt
  violet  thinking (reasoning tokens)
  cyan    answering (with tokens per second)
  red     an error the tray hit (hover for the text)

Menu: load a model (the router's aliases), unload the model (frees VRAM and RAM), stop / start the server, open the web
console and the server log, quit.

No console window ever opens: run it with pythonw.exe or as the windowed BasaltTray.exe (build.ps1), and every child
process starts with CREATE_NO_WINDOW.

Settings, in this order: environment (BASALT_HOME, BASALT_URL), then basalt_tray.json beside the script or the exe
({"home": "C:\\\\basalt", "url": "http://127.0.0.1:8080", "start_script": "start-basalt.ps1"}).
The API key is read at run time from the Windows Credential Manager (keyring service "basalt", user "api-key"); it is
never written anywhere and never shown.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

import psutil
import pystray
from PIL import Image, ImageDraw, ImageFont

APP = "Basalt"
POLL_S = 1.0
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)          # a hidden console: the script and its children show none
NEW_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
BREAKAWAY = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)  # the server outlives the tray
# never DETACHED_PROCESS: it cancels CREATE_NO_WINDOW and the shell then runs nothing (tested)

COLORS = {
    "off": (128, 128, 128), "empty": (235, 235, 235), "loading": (245, 166, 35), "ready": (46, 160, 67),
    "prompt": (52, 120, 246), "thinking": (150, 90, 220), "answering": (0, 184, 212), "error": (220, 50, 47),
}
LABELS = {
    "off": "server spento", "empty": "nessun modello in memoria", "loading": "caricamento", "ready": "pronto",
    "prompt": "legge il prompt", "thinking": "sta pensando", "answering": "sta rispondendo", "error": "errore",
}


# ---------------------------------------------------------------- settings

def _base_dir() -> Path:
    return Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent


@dataclass
class Settings:
    home: Path
    url: str
    start_script: str

    @classmethod
    def load(cls) -> "Settings":
        cfg = {}
        f = _base_dir() / "basalt_tray.json"
        if f.is_file():
            cfg = json.loads(f.read_text(encoding="utf-8"))
        home = os.environ.get("BASALT_HOME") or cfg.get("home") or ""
        url = os.environ.get("BASALT_URL") or cfg.get("url") or "http://127.0.0.1:8080"
        return cls(Path(home) if home else Path(), url.rstrip("/"), cfg.get("start_script", "start-basalt.ps1"))

    def problem(self) -> str | None:
        if not str(self.home) or str(self.home) == ".":
            return "BASALT_HOME non impostato (env o basalt_tray.json)"
        if not (self.home / self.start_script).is_file():
            return f"{self.start_script} non trovato in {self.home}"
        return None


# ---------------------------------------------------------------- server API

class Api:
    def __init__(self, url: str):
        self.url = url
        self._key: str | None = None

    def key(self) -> str:
        if self._key is None:
            import keyring                      # imported late: its Windows backend is slow to load
            self._key = keyring.get_password("basalt", "api-key") or ""
        return self._key

    def _req(self, path: str, body: dict | None = None, auth: bool = True, timeout: float = 3.0, retry: bool = True):
        headers = {"Content-Type": "application/json"}
        if auth and self.key():
            headers["Authorization"] = "Bearer " + self.key()
        req = urllib.request.Request(self.url + path, data=json.dumps(body).encode() if body is not None else None,
                                     method="POST" if body is not None else "GET", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 401 and auth and retry:    # the key was rotated: read it again from the Credential Manager, once
                self._key = None
                return self._req(path, body, auth, timeout, retry=False)
            raise

    def health(self):
        return self._req("/health", auth=False)

    def status(self):
        return self._req("/status")

    def models(self) -> list[dict]:
        return self._req("/v1/models")["data"]

    def load(self, model: str):
        return self._req("/v1/load", {"model": model}, timeout=900)

    def unload(self, model: str):
        return self._req("/v1/unload", {"model": model}, timeout=120)


# ---------------------------------------------------------------- state

@dataclass
class State:
    kind: str = "off"
    model: str | None = None
    detail: str = ""
    aliases: list[str] = field(default_factory=list)
    loaded: list[str] = field(default_factory=list)

    def line(self) -> str:
        head = f"{APP}: {LABELS[self.kind]}"
        if self.model and self.kind not in ("off", "empty"):
            head += f" · {self.model}"
        return head + (f" · {self.detail}" if self.detail else "")


def read_state(api: Api) -> State:
    try:
        h = api.health()
    except (urllib.error.URLError, OSError, ValueError):
        return State("off")
    st = State("empty", model=h.get("model"))
    try:
        ms = api.models()
        st.aliases = [m["id"] for m in ms]
        st.loaded = [m["id"] for m in ms if (m.get("status") or {}).get("value") == "loaded"]
    except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
        return State("error", detail=f"/v1/models: {e}")
    if h.get("loading"):
        st.kind = "loading"
        st.detail = f"{h['percent']:.0f}%" if isinstance(h.get("percent"), (int, float)) else ""
        return st
    if not h.get("loaded"):
        return st
    st.kind = "ready"
    try:
        s = api.status()
    except (urllib.error.URLError, OSError, ValueError):
        return st
    if s.get("busy"):
        phase = s.get("phase") or ""
        if phase.startswith("reading"):
            st.kind, st.detail = "prompt", f"{s.get('prompt_tokens', 0)} token"
        elif phase == "thinking":
            st.kind = "thinking"
        else:
            st.kind = "answering"
        if st.kind != "prompt" and s.get("tokens_per_s"):
            st.detail = f"{s['tokens_per_s']:.0f} tok/s"
        if s.get("queued"):
            st.detail += f" · {s['queued']} in coda"
    return st


# ---------------------------------------------------------------- icon

def icon_image(kind: str, size: int = 64) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = COLORS[kind]
    # a basalt column seen from above: a hexagon in the state's colour, a dark rim, a "B"
    r, cx, cy = size * 0.47, size / 2, size / 2
    import math
    pts = [(cx + r * math.cos(math.radians(60 * i - 30)), cy + r * math.sin(math.radians(60 * i - 30))) for i in range(6)]
    d.polygon(pts, fill=c + (255,), outline=(30, 30, 30, 255))
    d.line(pts + [pts[0]], fill=(30, 30, 30, 255), width=max(2, size // 16))
    try:
        font = ImageFont.truetype("segoeuib.ttf", int(size * 0.55))
    except OSError:
        font = ImageFont.load_default()
    ink = (20, 20, 20, 255) if kind in ("empty", "loading", "answering") else (255, 255, 255, 255)
    d.text((cx, cy + size * 0.02), "B", font=font, fill=ink, anchor="mm")
    return img


# ---------------------------------------------------------------- process control

def _is_ours(p: psutil.Process, home: Path, script: str) -> bool:
    try:
        exe = (p.info.get("exe") or "").lower()
        cmd = " ".join(p.info.get("cmdline") or []).lower()
    except (psutil.Error, TypeError):
        return False
    # only the install's own bin\basalt.exe: engines run from other folders (a build tree, a benchmark) are not ours
    ours = str(home / "bin" / "basalt.exe").lower()
    if exe == ours:
        return True                                            # the router and every engine it started
    if "serve.server" in cmd and ours in cmd:
        return True                                            # the python front end (--engine-bin <ours>)
    return str(home / script).lower() in cmd                   # the start script's shell


def server_processes(s: Settings) -> list[psutil.Process]:
    return [p for p in psutil.process_iter(["pid", "exe", "cmdline"]) if _is_ours(p, s.home, s.start_script)]


def stop_server(s: Settings, api: Api, st: State) -> str:
    for m in st.loaded:                                        # give the GPU back cleanly first
        try:
            api.unload(m)
        except (urllib.error.URLError, OSError, ValueError):
            pass
    procs = server_processes(s)
    for p in procs:
        try:
            p.terminate()
        except psutil.Error:
            pass
    gone, alive = psutil.wait_procs(procs, timeout=10)
    for p in alive:                                            # an orphan engine survives its shell: kill it
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=5)
    left = server_processes(s)
    return f"fermati {len(procs)} processi" + (f", {len(left)} ancora vivi" if left else "")


def start_server(s: Settings) -> str:
    if server_processes(s):
        return "già avviato"
    shell = "pwsh.exe" if _which("pwsh.exe") else "powershell.exe"
    cmd = [shell, "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-ExecutionPolicy", "Bypass",
           "-File", str(s.home / s.start_script)]
    kw = dict(cwd=str(s.home), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    try:
        subprocess.Popen(cmd, creationflags=NO_WINDOW | NEW_GROUP | BREAKAWAY, **kw)
    except OSError:                                            # a job that forbids breakaway: start inside it
        subprocess.Popen(cmd, creationflags=NO_WINDOW | NEW_GROUP, **kw)
    return "avvio in corso"


def _which(name: str) -> bool:
    return any((Path(d) / name).is_file() for d in os.environ.get("PATH", "").split(os.pathsep) if d)


# ---------------------------------------------------------------- app

class Tray:
    def __init__(self):
        self.s = Settings.load()
        self.api = Api(self.s.url)
        self.state = State()
        self.note = ""                         # the last action's outcome, shown for a while in the menu
        self.note_until = 0.0
        self.busy_action = False
        self.icon = pystray.Icon("basalt", icon_image("off"), APP, menu=pystray.Menu(self._items))
        self.icons = {k: icon_image(k) for k in COLORS}

    # menu built on every open, from the current state
    def _items(self):
        st = self.state
        yield pystray.MenuItem(st.line(), None, enabled=False)
        if self.note and time.time() < self.note_until:
            yield pystray.MenuItem(self.note, None, enabled=False)
        yield pystray.Menu.SEPARATOR
        up = st.kind != "off"
        loads = [pystray.MenuItem(a + (" (in memoria)" if a in st.loaded else ""), self._load(a),
                                  enabled=a not in st.loaded and not self.busy_action) for a in st.aliases]
        yield pystray.MenuItem("Carica modello", pystray.Menu(*loads) if loads else None, enabled=up and bool(loads))
        yield pystray.MenuItem("Scarica modello (libera VRAM e RAM)", self._unload,
                               enabled=up and bool(st.loaded) and not self.busy_action)
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Ferma server", self._stop, enabled=up and not self.busy_action)
        yield pystray.MenuItem("Avvia server", self._start, enabled=not up and not self.busy_action
                               and self.s.problem() is None)
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Apri console web", lambda: webbrowser.open(self.s.url + "/"), enabled=up)
        yield pystray.MenuItem("Apri log del server", self._open_log)
        yield pystray.MenuItem("Esci (il server resta acceso)", lambda: self.icon.stop())

    def _run(self, what, fn):
        def go():
            self.busy_action = True
            self._say(what + "…", 600)
            try:
                self._say(f"{what}: {fn()}", 30)
            except Exception as e:  # noqa: BLE001 - shown to the user, never swallowed
                self._say(f"{what}: errore {e}", 60)
            finally:
                self.busy_action = False
        threading.Thread(target=go, daemon=True).start()

    def _say(self, text, secs):
        self.note, self.note_until = text, time.time() + secs
        self.icon.update_menu()

    def _load(self, alias):
        return lambda: self._run(f"carico {alias}", lambda: self.api.load(alias).get("status", "ok"))

    def _unload(self):
        models = list(self.state.loaded)
        self._run("scarico " + ", ".join(models),
                  lambda: ", ".join(str(self.api.unload(m).get("status", "ok")) for m in models))

    def _stop(self):
        self._run("fermo il server", lambda: stop_server(self.s, self.api, self.state))

    def _start(self):
        self._run("avvio il server", lambda: start_server(self.s))

    def _open_log(self):
        log = self.s.home / "ops" / "run" / "serve.log"
        if log.is_file():
            os.startfile(log)  # noqa: S606 - opens in the user's text editor
        else:
            self._say(f"log non trovato: {log}", 30)

    def _poll(self):
        last = None
        while self.icon.visible or last is None:
            try:
                st = read_state(self.api)
            except Exception as e:  # noqa: BLE001
                st = State("error", detail=str(e)[:80])
            problem = self.s.problem()
            if st.kind == "off" and problem:
                st.detail = problem
            self.state = st
            line = st.line()
            if line != last:
                self.icon.icon = self.icons[st.kind]
                self.icon.title = line[:127]                   # the Windows tooltip limit
                self.icon.update_menu()
                last = line
            time.sleep(POLL_S)

    def run(self):
        def setup(icon):
            icon.visible = True
            threading.Thread(target=self._poll, daemon=True).start()
        self.icon.run(setup)


def single_instance() -> bool:
    """A named Windows mutex: a second tray exits at once instead of adding a second icon."""
    if os.name != "nt":
        return True
    import ctypes
    k32 = ctypes.windll.kernel32
    single_instance.handle = k32.CreateMutexW(None, False, "Local\\BasaltTray")
    return k32.GetLastError() != 183                        # ERROR_ALREADY_EXISTS


def main():
    if not single_instance():
        return
    Tray().run()


if __name__ == "__main__":
    main()
