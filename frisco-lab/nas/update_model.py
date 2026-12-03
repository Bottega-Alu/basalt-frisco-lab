"""Rename one Open WebUI model entry and rewrite its description, keeping params, is_active and access grants.

Runs INSIDE the Open WebUI container, through the app's own models API — never raw SQL:
    ssh <nas-host> 'sudo -n docker exec -i -w /app/backend open-webui python3 -' < update_model.py
Values below are the 2026-11-30 switch of `gemma` to upstream Gemma 4 (original description in Italian).
On 2026-11-29 the same script set "Gemma 4 · 26B-A4B · ~128 tok/s (~100 a 16k)" after the split-decode kernel."""
import asyncio

from open_webui.models.access_grants import AccessGrants
from open_webui.models.models import ModelForm, ModelMeta, ModelParams, Models

MODEL_ID = "gemma"
NAME = "Gemma 4 · 26B-A4B · ~180 tok/s (upstream)"
DESCRIPTION = ("Official Gemma 4 (upstream 0d6524cd, jesdga NVFP4-F8 pack with drafter), text only, ctx 64k kv fp8, "
               "thinking on by default. API smoke 30/11: 173-202 tok/s in chat; bench 2k-16k 229-262 tok/s; "
               "prefill ~12-17k tok/s")
COMMIT = "switch to upstream Gemma 4"


async def main():
    cur = await Models.get_model_by_id(MODEL_ID)
    if cur is None:
        raise SystemExit(f"no model entry {MODEL_ID!r}")
    grants = [g.model_dump() for g in await AccessGrants.get_grants_by_resource("model", MODEL_ID)]
    meta = cur.meta.model_dump()
    meta["description"] = DESCRIPTION
    form = ModelForm(id=MODEL_ID, base_model_id=cur.base_model_id, name=NAME, meta=ModelMeta(**meta),
                     params=ModelParams(**cur.params.model_dump()), is_active=cur.is_active,
                     access_grants=grants, commit_message=COMMIT)
    m = await Models.update_model_by_id(MODEL_ID, form)
    print("updated", m.id, "|", m.name, "| grants", len(grants))


asyncio.run(main())
