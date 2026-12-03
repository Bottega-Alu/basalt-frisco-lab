"""Share an Open WebUI model entry with a group (read access), then print the resulting grants.

NOT EXECUTED in this form: written for this folder from the Open WebUI 0.13.4 API that the other scripts use
(AccessGrants.grant_access(resource_type, resource_id, principal_type, principal_id, permission), idempotent).
Runs INSIDE the container, never as raw SQL:
    ssh <nas-host> 'sudo -n docker exec -i -w /app/backend -e OWUI_GROUP_ID open-webui python3 -' < grant_access.py"""
import asyncio
import os

from open_webui.models.access_grants import AccessGrants

MODELS = ["qwen-abliterated", "persona"]            # entries to share
GROUP = os.environ.get("OWUI_GROUP_ID", "<group-id>")  # the target group's id (private)


async def main():
    if GROUP.startswith("<"):
        raise SystemExit("set OWUI_GROUP_ID to the group's id")
    for mid in MODELS:
        await AccessGrants.grant_access("model", mid, "group", GROUP, "read")
        grants = await AccessGrants.get_grants_by_resource("model", mid)
        print(mid, [(g.principal_type, g.permission) for g in grants])


asyncio.run(main())
