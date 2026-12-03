# Open WebUI on the NAS as the Basalt front end

```
 browser / phone ──► Open WebUI 0.13.4 (Docker container `open-webui` on the NAS, port 3000)
                          │  OpenAI-compatible connection, Bearer API key,
                          │  extra header  X-Basalt-Timings: summary
                          ▼
                     Basalt router on the PC  http://<lan-ip>:8080/v1
                     (aliases: qwen, qwen-abliterated, qwen-iq3, gemma, inkling; one model loaded at a time)
```

## Connection

- **Basalt side** (`install/basalt_config.json`): `server.host = 0.0.0.0`, `port = 8080`, `allowed-host` lists the PC's
  LAN address plus `localhost` / `127.0.0.1` (host-header check). The API key comes from Windows Credential
  Manager (`start-basalt.ps1`); the server refuses to start without it. Windows firewall: inbound 8080 allowed only
  from the NAS address.
- **Open WebUI side**: Admin → Settings → Connections → OpenAI API → add `http://<lan-ip>:8080/v1` with the Basalt
  key. In the connection's gear → Advanced → Headers (JSON):
  ```json
  {"X-Basalt-Timings": "summary"}
  ```
  It is stored in Open WebUI's config under `openai.api_configs["<index>"].headers`. With this header Basalt's
  local [norms patch](../install/norms.patch) replaces the long llama.cpp-style `timings` with four short lines
  (status light vs the model's usual speed, tok/s, prompt read, context used). Open WebUI merges `usage` +
  `timings` into the message and shows them in the (i) tooltip under each answer. Benchmarks do not send the
  header and still get the full timings.
- Model switching: the router loads the alias named in the request and unloads the previous one (one GPU). A swap
  costs 5-50 s depending on the pack (gemma ~5 s, Qwen packs 25-45 s; see [../bench/api-router/](../bench/api-router/)).

## Model entries: name = parameters + speed

Each alias gets an Open WebUI model entry whose **display name carries the architecture size and the measured
decode speed**, so a user picks with numbers in front of them. The description says where the numbers come from.

| Alias | Display name (as set) | Source of the tok/s |
|---|---|---|
| `qwen` | Qwen3.8 Flash-Next · 177B-A7B · ~57 tok/s | API bench 24/11 |
| `qwen-abliterated` | Qwen3.8 Flash-Next abliterated · 177B-A7B · ~60 tok/s | API bench 24/11 |
| `qwen-iq3` | Qwen3.8 Flash-Next IQ3 · 177B-A7B · ~80 tok/s | API bench 24/11 |
| `gemma` | 28/11: Gemma 4 · 26B-A4B · ~116 tok/s → 29/11: ~128 tok/s (~100 at 16k) → 30/11: **Gemma 4 · 26B-A4B · ~180 tok/s (upstream)** | API bench 24/11, split-decode bench 29/11, upstream smoke 30/11 |
| `inkling` | Inkling 2 Mini · 26B-A3B · ~40 tok/s | API bench 24/11 |

Parameter counts come from the `.basalt` packs (tensor shapes + expert layout); for Qwen3.8 Flash-Next 51B of the
177B are per-layer embeddings, ~7B active. Derived entries (a system-prompt persona on top of an alias) follow the
same pattern: "<persona> · <base> · ~N tok/s".

## How the entries are written: Open WebUI's own Python API, never SQL

Model entries, their history and access grants live in Open WebUI's database (`model`, `model_history`,
`access_grant` tables). **Never write those tables with SQL**: the app's ORM keeps history rows, normalises fields
and manages grants. Instead run a short Python script **inside the container**, using the app's own classes:

```sh
# from the admin workstation; <nas-host> is reached with the operator's normal SSH setup
ssh <nas-host> 'sudo -n docker exec -i -w /app/backend -e OWUI_ADMIN_ID open-webui python3 -' < rename_models.py
```

(`-e OWUI_ADMIN_ID` forwards a variable that must exist in the remote shell; or edit the placeholder in the script.)

APIs used (Open WebUI 0.13.4, `open_webui.models.*`):

| Call | Use |
|---|---|
| `Models.get_model_by_id(id)` | read the current entry (meta, params, `is_active`, `base_model_id`) |
| `Models.insert_new_model(ModelForm, user_id)` | create an entry owned by the admin user |
| `Models.update_model_by_id(id, ModelForm)` | update; **pass `access_grants` explicitly** (it calls `replace_access_grants`) |
| `AccessGrants.get_grants_by_resource("model", id)` | read the grants to carry them over |
| `AccessGrants.grant_access("model", id, principal_type, principal_id, "read")` | share a model with a group or user |

Visibility rule observed: a model entry with no grants is visible to the admin only. The instance has a dedicated
user group intended for the unfiltered models (`qwen-abliterated` and the persona built on it); which grants exist
today was not re-read for this write-up.

## Scripts

| Script | What it does | Ran as-is? |
|---|---|---|
| [rename_models.py](rename_models.py) | sets name + description of every alias entry, creating missing ones, keeping params and grants | ran 28/11; here the admin id is a placeholder, descriptions are translated and the persona row is removed |
| [update_model.py](update_model.py) | renames one entry and rewrites its description, grants preserved (used for `gemma` on 29/11 and 30/11) | ran; here id/name/description are lifted into constants and the description is translated |
| [add_derived_model.py](add_derived_model.py) | creates a persona entry on top of an alias with a system prompt | yes (28/11) with a private persona prompt; the prompt here is a placeholder |
| [grant_access.py](grant_access.py) | grants `read` on a model to a group | **no**: written for this folder from the API above, not executed |

All ids in the scripts are placeholders (`<admin-user-id>`, `<group-id>`): Open WebUI user and group ids are
private.
