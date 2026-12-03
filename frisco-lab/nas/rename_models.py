"""Name every Basalt alias in Open WebUI with its parameters and measured decode speed.

Runs INSIDE the Open WebUI container (Open WebUI 0.13.4), through the app's own models API — never raw SQL:
    ssh <nas-host> 'sudo -n docker exec -i -w /app/backend open-webui python3 -' < rename_models.py
Creates missing entries (owned by the admin user), updates existing ones keeping params, is_active and access grants.
Names/descriptions are the ones set on 2026-11-28 (descriptions were in Italian; translated here)."""
import asyncio
import os

from open_webui.models.access_grants import AccessGrants
from open_webui.models.models import ModelForm, ModelMeta, ModelParams, Models

ADMIN = os.environ.get("OWUI_ADMIN_ID", "<admin-user-id>")   # the admin user's id in Open WebUI (private)
NOTE = "params from the .basalt pack (tensors + expert layout); tok/s = mean decode on a short chat, API bench 24/11"
# id -> (name, description)
NAMES = {
    "qwen": ("Qwen3.8 Flash-Next · 177B-A7B · ~57 tok/s",
             "NVFP4/DQ6_K. 177B total (51B are per-layer embeddings), ~7B active"),
    "qwen-abliterated": ("Qwen3.8 Flash-Next abliterated · 177B-A7B · ~60 tok/s", "as qwen, refusal direction removed"),
    "qwen-iq3": ("Qwen3.8 Flash-Next IQ3 · 177B-A7B · ~80 tok/s", "UD-IQ3_XXS: faster, slightly lower quality"),
    "gemma": ("Gemma 4 · 26B-A4B · ~116 tok/s", "NVFP4, text only"),
    "inkling": ("Inkling 2 Mini · 26B-A3B · ~40 tok/s", "NVFP4/MX8"),
}


async def main():
    if ADMIN.startswith("<"):
        raise SystemExit("set OWUI_ADMIN_ID to the admin user's id")
    for mid, (name, desc) in NAMES.items():
        cur = await Models.get_model_by_id(mid)
        desc = f"{desc}. {NOTE}"
        if cur is None:
            form = ModelForm(id=mid, base_model_id=None, name=name, meta=ModelMeta(description=desc),
                             params=ModelParams(), commit_message="name with parameters and tok/s")
            m = await Models.insert_new_model(form, ADMIN)
            print("created ", m.id, "|", m.name)
            continue
        # carry the grants over: update_model_by_id replaces them with what the form holds
        grants = [g.model_dump() for g in await AccessGrants.get_grants_by_resource("model", mid)]
        meta = cur.meta.model_dump()
        meta["description"] = desc
        form = ModelForm(id=mid, base_model_id=cur.base_model_id, name=name, meta=ModelMeta(**meta),
                         params=ModelParams(**cur.params.model_dump()), is_active=cur.is_active,
                         access_grants=grants, commit_message="name with parameters and tok/s")
        m = await Models.update_model_by_id(mid, form)
        print("updated ", m.id, "|", m.name, "| grants", len(grants), "| params", sorted(m.params.model_dump()))


asyncio.run(main())
