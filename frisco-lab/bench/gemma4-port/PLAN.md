# Port `gemma4` (google/gemma-4-26B-A4B-it) su Basalt — piano e stima

Stato al 2026-11-22. Fase 0 chiusa: toolchain Windows (MSVC 19.44 + nvcc 13.5 da wheel pip, `.work/toolchain/`),
build v0.5.0 da sorgente 770/770, ctest cpu 85/85, `greedy_identity.py` vs `bin/basalt.exe` → GREEDY IDENTICAL
(`.work/gemma4/greedy-identity-v050.log`).

## Gemma 4 26B-A4B (config.json HF)
30 layer, 5 sliding (window 1024, head_dim 256, 8 KV) : 1 global (head_dim 512, 2 KV, K=V); hidden 2816, 16 heads;
per layer: MoE 128 expert top-8 (inter 704) **+** MLP denso 2112 in parallelo; GeGLU (gelu tanh); RMSNorm (1+w) con
pre/post norm; embedding tied vocab 262k scalato sqrt(d); final logit softcap 30; vision+audio (ignorati in v1).

## Cosa NON si riusa (ricognizione sul sorgente, file:line nel report dell'agente)
- Stack denso condiviso (`dense::`, usato da qwen35): solo SwiGLU, head_dim 256 fisso, geometria globale (no head_dim
  per layer), niente sliding window, niente MoE, niente post-norm, niente softcap (`src/dense/model.cpp:48-55`).
- Kernel MoE NVFP4 di prompt: dims cablate `kN=2560, kFF=640` (`src/prefill/moe_fp4.cu:472`); CPU expert
  `kActMaxWidth=2560` < 2816; nessuna GeGLU in nessun kernel expert; router solo SqrtSoftplus/Sigmoid.
- Attention: solo head 256 causale senza window; head 512 + K=V + window + dual RoPE = nuovo.
- Tokenizer: solo byte-level BPE; Gemma è SentencePiece-style (▁, byte fallback) → modalità nuova C++ + Python.

## Cosa si riusa
Loader/LoadPlan, session engine, conversation cache, sampler, `window_gemm`, MMVQ/MMQ, `moe_mmq` (generico, prompt
experts; serve variante GeGLU), RAM expert tier/pool CPU (da generalizzare oltre 2560), struttura converter `Arch`,
`frontend.ChatTemplate` per il dialect. Drafter non obbligatorio (`--spec 0`).

## Fasi
| # | Fase | Contenuto | Gate |
|---|------|-----------|------|
| 1 | Riferimento | forward di riferimento BF16 (transformers, CPU, ~52 GB RAM) su 3 prompt: logit/token dump | dump salvati |
| 2 | Converter | `tools/convert/arch/gemma4.py` + reader safetensors BF16 → expert NVFP4, denso Q8_0, tokenizer, meta | `verify_pack` + round-trip dequant vs BF16 |
| 3 | Tokenizer + dialect | modalità SentencePiece in `bpe.cpp`/`tokenizer.py`; `serve/models/gemma4.py` | parità token id vs HF tokenizer su corpus |
| 4 | Engine v1 | `src/models/gemma4/`: adapter, pack, session, forward; attention head 256 window + 512 K=V; MoE+denso parallelo GeGLU; tutto plain decode, expert in RAM tier + cache VRAM | greedy = riferimento (token) su 3 prompt, parity test per ogni kernel nuovo |
| 5 | Prefill + perf | `moe_mmq` GeGLU per il prompt, chunking, bench | `basalt-bench` conv/struct/prose + pp16k |
| 6 | Integrazione | router config, Open WebUI, (opz.) abliteration | A/B vs qwen |

## Stima
Nuovo codice ~6–10k righe (model folder 3–5k, kernel attention 0,8–1,5k, MoE GeGLU/dims 1–2k, tokenizer ~0,3k,
converter 0,6–0,9k, dialect ~0,1k). Lavoro agentico: **più giorni**, con molti token; rischio alto su: struttura
MoE+denso parallela, larghezze 704/2112 vs allineamenti 128/256, attention head 512 K=V, fedeltà tokenizer.

## Nota di valore
Gemma 26B-A4B in NVFP4 ≈ 13 GB expert + 2–3 GB denso: quasi tutto in VRAM su 16 GB, quindi il vantaggio tipico di
Basalt (MoE enormi da RAM) è piccolo; la velocità attesa è da dimostrare rispetto a llama.cpp.

## Esito fasi 1-3 (2026-11-22)
- F1 riferimento: `ref/` (256 tok max; conv 199, struct 129, prose 168 fino a `<turn|>`), `ref64/`; transformers 5.24, torch 2.15 CPU.
- F2 converter: worktree `.work/basalt-gemma4` (branch `gemma4` da origin/main 85f797f0, NON committato): `tools/convert/arch/gemma4.py`,
  `tools/convert/gemma4_bf16.py`, dispatch in `convert.py`/`verify_pack.py`. Sorgente: GGUF BF16 di llama.cpp
  (`models/src/gemma-4-26B-A4B-it-BF16.gguf`, 50,5 GB). Pack `models/Gemma-4-26B-A4B-it-NVFP4.basalt` 14,449 GiB in 64 min.
  Round-trip (`roundtrip.py`): expert NVFP4 rel RMS 8,1 %, cos 0,9967 (gate/up non scambiati: incrociato 1,4); Q8_0 rel 0,55-0,62 %.
- F3 tokenizer: `tools/tokenizer.py` modalità `gemma4` (SPM-BPE, byte fallback, merges.json): 0 differenze su 143.525 token
  vs HF (`tok_parity.py`, sia da tokenizer.json sia da GGUF); prompt id = riferimento.
- F3 dialect: `serve/models/gemma4.py` + `serve/tests/test_gemma4_dialect.py` (9 test OK); template = HF in 5 casi
  (`template_parity.py`); suite serve 1283 test: 11 fail preesistenti su Windows anche su origin/main, nessuna regressione.

## Esito fase 4 v1 (2026-11-22)
- `src/models/gemma4/` (adapter, pack, model, session, ops.cu ~1,1k righe) + `Act::Gelu` in `native_expert_grouped` (iq_kernels).
  Densi Q8_0 in VRAM (MMVQ), expert NVFP4 tutti in RAM pinned + cache VRAM LRU per layer (111-116/128 per layer con 2,9 GB
  di VRAM occupati da altro), miss copiati via PCIe; tutto su GPU. Attention mia (online softmax, SWA ring window+16, full f16),
  checkpoint = ring SWA. Righe per chiamata 8 (prefill lento: v1). Niente tokenizer C++ (il server manda gli id), niente --batch.
- Bug trovato col confronto per sotto-passo (`layer_cmp.py`, `np_layer.py`, `moe_variants.py`): pesi del router (lv[0]
  sovrascritto prima di fare da massimo). Dopo il fix layer 0 cos 0,99999 vs HF.
- Gate (`engine_gate.py`, log `gate-v1.log`): teacher forcing top-1 96,0 / 98,5 / 95,2 %, riferimento nel top-5 100 %
  (conv/struct/prose); decode ~54 tok/s incluso il prompt; hit cache expert ~99-100 %. GATE OK.
- Da fare (fase 5+): prefill a chunk grandi (MMQ GeGLU), graphs, --batch, tokenizer C++, integrazione serve
  (modelfile.py TOKENIZER_SECTIONS senza merges.json, dialect già pronto), router config, ToolForm grammar da verificare.

## Fase 5 - step 1-3 (2026-11-22)
- Prompt path: chunk da 512 righe; densi Q8_0 e expert NVFP4 su MMQ (`mmq::swiglu` ha la forma `gelu`), expert a passate
  sugli slot della cache. Bug trovato: MMQ ricava lo stride fra expert in blocchi (expert_bytes / 36) -> slot della cache a
  stride multiplo di 144 B (lcm 36,16), arena con read-past azzerato. Ring SWA = window + 512.
- Decode: piano degli expert costruito sulla GPU (tabella slot in VRAM, miss letti dalla RAM pinned mapped via PCIe), LRU e
  copie dei miss una volta per finestra -> niente sync per layer. Router riscritto (logits su tutta la GPU + top-k a warp):
  da 5,2 a 0,7 ms/token.
- Misure (log gate-p5-final.log, pp-p5-final.log): decode 87-90 tok/s (prima 54); prefill pp512 2379, pp2048 3075,
  pp8192 2248, pp16000 1650 tok/s. Gate teacher forcing 97,0 / 98,5 / 92,9 %, top-5 100 %. ctest mmq/expert 21/21.
- Restano: attention del prompt tiled (a 16k è quadratica naive), CUDA graphs, integrazione serve/router.
