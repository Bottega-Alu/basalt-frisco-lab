"""Rotate the Basalt API key in Open WebUI's OpenAI connection (Open WebUI 0.13.x).

Runs INSIDE the Open WebUI container, through the app's own Config model (Config.upsert, what the admin page does;
never raw SQL). The keys arrive on stdin, line 1, tab-separated "<new>\t<old>[\t<old>...]", before this script, so
they are never on a command line; the output names connections and says OLD / NEW / other, never a key:

    { python -c "import keyring, sys; sys.stdout.buffer.write(...)"; cat rotate_connection_key.py; } |
      ssh <nas-host> 'sudo -n docker exec -i -w /app/backend open-webui python3 -c
        "import sys; KEYS=sys.stdin.readline().strip(); MODE=\"inspect\"; exec(sys.stdin.read())"'

MODE="inspect" only reports; MODE="apply" replaces every connection that holds an old key. The running app reads the
connection from the database on each request: no restart. Write the keys as bytes (or strip them): a Windows text
stdout adds "\r", and a key stored with it fails every request.
"""
import asyncio, os
new, *olds = [k.strip() for k in KEYS.split("\t") if k.strip()]
from open_webui.models.config import Config
def kind(k):
    k = (k or "").strip()
    return "NEW" if k == new else ("OLD" if k in olds else ("empty" if not k else "other"))
async def main():
    urls = await Config.get("openai.api_base_urls", []); keys = list(await Config.get("openai.api_keys", []))
    print("env OPENAI_API_KEYS set:", bool(os.environ.get("OPENAI_API_KEYS")))
    for i, u in enumerate(urls):
        k = keys[i] if i < len(keys) else ""
        print(i, u, "| key:", kind(k), "| clean:", k == k.strip())
    hits = [i for i, k in enumerate(keys) if kind(k) == "OLD"]
    if MODE == "apply" and hits:
        for i in hits: keys[i] = new
        await Config.upsert({"openai.api_keys": keys})
        print("saved; stored now:", [(kind(k), k == k.strip()) for k in await Config.get("openai.api_keys", [])])
asyncio.run(main())
