"""Create a derived Open WebUI model (a system-prompt persona) on top of a Basalt alias. Idempotent: does nothing if
the id exists.

Runs INSIDE the Open WebUI container, through the app's own models API — never raw SQL:
    ssh <nas-host> 'sudo -n docker exec -i -w /app/backend -e OWUI_ADMIN_ID open-webui python3 -' < add_derived_model.py
The persona actually installed on 2026-11-28 had a private, personal system prompt; it is replaced by a placeholder.
A new entry has no access grants: only the admin sees it until grant_access.py (or the UI) shares it."""
import asyncio
import os

from open_webui.models.models import ModelForm, ModelMeta, ModelParams, Models

ADMIN = os.environ.get("OWUI_ADMIN_ID", "<admin-user-id>")
MODEL_ID = "persona"                      # new entry id
BASE = "qwen-abliterated"                 # the Basalt alias it runs on
NAME = "Persona · Qwen abliterated 177B-A7B · ~60 tok/s"
SYSTEM = """# Who you are
<persona description: role, tone, what the model is and runs on (local Qwen3.8 Flash-Next via Basalt), what it can
and cannot access (no internet, no memory between chats unless Open WebUI passes it in)>

# How to answer
<structure, language, length>"""


async def main():
    if ADMIN.startswith("<"):
        raise SystemExit("set OWUI_ADMIN_ID to the admin user's id")
    if await Models.get_model_by_id(MODEL_ID):
        print(MODEL_ID, "already exists: nothing changed")
        return
    form = ModelForm(id=MODEL_ID, base_model_id=BASE, name=NAME,
                     meta=ModelMeta(description=f"system-prompt persona on {BASE} (Basalt)"),
                     params=ModelParams(system=SYSTEM, max_tokens=8192), commit_message="persona")
    m = await Models.insert_new_model(form, ADMIN)
    print("created", m.id, m.base_model_id, m.name, "system chars", len(m.params.model_dump().get("system", "")))


asyncio.run(main())
