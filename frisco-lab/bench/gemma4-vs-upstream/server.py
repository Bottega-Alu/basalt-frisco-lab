"""Basalt router: load / unload a model and print its status after. Usage: server.py load|unload MODEL"""
import json
import sys
import time
import urllib.request

import keyring

KEY = keyring.get_password("basalt", "api-key")
BASE = "http://127.0.0.1:8080"


def call(path, body=None):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                 method="POST" if body is not None else "GET",
                                 headers={"Authorization": "Bearer " + KEY, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


action, model = sys.argv[1:3]
t0 = time.time()
r = call(f"/v1/{action}", {"model": model})
st = {m["id"]: (m.get("status") or {}).get("value") for m in call("/v1/models")["data"]}
print(f"{action} {model}: {r.get('status')} in {time.time() - t0:.1f}s; models {st}", flush=True)
