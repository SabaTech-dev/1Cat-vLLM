# Estado del fork — SabaTech-dev/1Cat-vLLM

> Última actualización: 2026-09-18 (sync con upstream + clasificación de las 78 branches)

## SYNC MAIN ↔ UPSTREAM (2026-09-18) — HECHO

- main sincronizada con upstream/main (b711d5304525) vía merge: **nuevo sha 201dfad406e0794b76c9bbc7a86382e97824ab3a**.
- Estado vs upstream: **0 detrás / 3 adelante** (2 commits de docs + 1 commit de merge). FORK-STATUS.md preservado.
- La API `merge-upstream` devolvió 404 pese a fork registrado; se hizo vía clone mirror + merge + push.

## NUESTRO TRABAJO EN ESTE FORK (clasificación de las 78 branches, 2026-09-18)

Análisis con `git cherry` contra upstream/main (equivalencia de parche). Excluye `main`:
77 branches → **61 ya en upstream / 11 con trabajo único / 5 obsoletas**.

### Clase (ii) — trabajo único valioso, ranking por valor de mejora SM70/Volta

1. **sprint/f1-triton-attn** — 47 commits (+3875 líneas): backend propio **TRITON_PAGED**
   (paged-attention Triton para Volta), KV cache int8/int4 por cabeza, tiles QSA pre-Ampere
   (issues #441/#469), port del KV watermark (#44594), CUDA graphs decode-only, LIFO
   free-block reuse, hooks GDN warmup + INT8_CLIP. Incluye su propio disable de all-reduce.
2. **agent/private-v100-dsv4-deterministic-fp8-tactics-20260827** — bugfixes de acumulación
   FP8/MXFP4 en DeepSeek V4 (preservar acumulación por defecto, rutas decode no probadas off).
3. **agent/v100-dflash2-labd-chain-20260828-031506** — estabiliza cadenas DFlash2 en TP4,
   verificador exacto q32, cadenas drafter-free + resultados.
4. **agent/private-v100-dsv4-fused-fp16-aux-20260827** — revisión del kernel de fusión
   auxiliar FP16 exacta para V4.
5. **agent/v100-dsv4-pp2tp4-fused-fp16-aux-20260826** — kernel original de fusión de GEMVs
   auxiliares FP16 V4 + docs de screens rechazados (probablemente subsumido por el #4).
6. **codex/v100-glm53-fp16-quality-perf-20260828-040813** — preserva acumulación NVFP4 GLM
   en `csrc/sm70_turbomind/ops/awq_sm70_gemm.cu`.
7. **codex/v100-glm53-nvfp4-quality-guard-20260828-135709** — restaura quality guard NVFP4
   GLM (mismo fichero que el #6: mergear en ese orden y resolver solape).
8. **codex/v100-qwen38-flash-next-prefill-20260827-000848** — sube occupancy de
   selected-attention Qwen3.8 (`vllm/models/qwen4_exp/nvidia/ops/qsa.py`).
9. **contrib/restore-sm70-build + contrib/sm70-disable-custom-allreduce** — el MISMO commit
   (65dcec21f): disable custom all-reduce en SM70/Volta; es el contenido restante de #431 y #435.
10. **docs/adoption-plan-20260901** — solo documentación (roadmap F3–F7, 809 líneas, 4 ficheros).

### Clase (iii) — obsoletas (se dejan en sitio, sin borrar)

- codex/v100-dflash2-fp8-verify20-20260828-130320 (solo doc de diseño, campaña superada)
- dependabot/pip/chardet-7.6.0, datasets-5.0.1, minor-update-61b22425ee,
  prometheus-fastapi-instrumentator (bumps de dependencias ya superados por upstream)

## PRs ABIERTOS AL UPSTREAM (estado sobre upstream main actual, 2026-09-18)

- **#435** (restore SM70 compilation, 3 csrc fixes): OPEN, **mergeable=MERGEABLE**,
  mergeState=**UNSTABLE** (checks sin pasar). Los 3 fixes de csrc (cumem_allocator
  fabric-guard, etc.) **ya están absorbidos en upstream main**; el diff restante del PR es
  únicamente el parche de all-reduce, idéntico al de #431.
- **#431** (disable custom all-reduce SM70 TP2): OPEN, **mergeable=MERGEABLE**,
  mergeState=**UNSTABLE**. El parche NO existe en upstream (`use_custom_allreduce()` sigue
  devolviendo True incondicional). OJO: upstream acaba de activar rutas all-reduce en SM70
  TP4 (#605 perf/sm70-tp4-allreduce-defaults) — validar dirección antes de insistir.
- sprint/f1-triton-attn lleva un disable de all-reduce propio (commit aparte, mismo efecto):
  al mergearlo, el parche de #431 queda cubierto.

## PLAN DE MERGE RECOMENDADO (fork → producción; nada mergado aún)

1. `sprint/f1-triton-attn` (el de mayor valor; cubre también el disable de all-reduce).
2. `agent/private-v100-dsv4-deterministic-fp8-tactics-20260827`.
3. `agent/v100-dflash2-labd-chain-20260828-031506`.
4. `agent/private-v100-dsv4-fused-fp16-aux-20260827` → verificar si el 26 aún aporta.
5. `codex/v100-glm53-fp16-quality-perf` → después `codex/v100-glm53-nvfp4-quality-guard`
   (mismo fichero csrc, resolver solape).
6. `codex/v100-qwen38-flash-next-prefill-20260827-000848`.
7. `docs/adoption-plan-20260901` (solo docs).
8. Upstream: decidir #431 con maintainer (el parche quedará ya integrado en nuestro árbol vía
   sprint; #435 está absorbido salvo el all-reduce — mismo destino que #431).

## Posición de serving (2026-09-18)

- Prod: v1.5.0 (último release), denso, health estable.
- MoE híbrido vía vLLM: upstream main lo sirve YA (medido: single 91.2/101.0, 6-stream 392.3
  agregados, ctx 32K TP2) — build desde main el día que se active.
- Upstream sigue avanzando fuerte en SM70 (E4M3 KV, Q8192 prefill, Mamba grid #645, FP8 KV
  graphs B32) — revisar solapes con clase (ii) antes de cada merge.
- Benchmarks completos: repo sabatech-sm70-qflash, ROADMAP.md sección SERVING STACK.

> **Regla de ubicación de docs (corrección Joker 09-nov):** TODO lo referente a
> 1Cat-vLLM (releases, A/B, issues upstream, benchmarks del motor) se documenta en
> ESTE fork (`/srv/build-1cat/src-v151`, rama de campaña) — NO en `/srv/qflash`,
> que es el repo de `SabaTech-dev/sabatech-sm70-qflash` (campaña del motor qflash).
> Qflash conserva sus logs rodantes (CHANGELOG/ROADMAP/FORK-STATUS) como registro
> de campaña, pero los documentos temáticos 1Cat viven aquí.

---

## BARRIDO UPSTREAM — SWEEP 2026-11-11 (ventana 08-nov → 11-nov)

> Corrección de premisa: el checkout de docs de esta campaña es `/srv/build-1cat/src-v151`
> (rama `retest/v1.5.1-fork-merge`), no `/srv/qflash` (campaña anterior). Los bloques
> de sweep de aquí en adelante viven en este fichero.

### Nuestros PRs/issues upstream (estado real 11-nov)

| Ref | Estado | Movimiento |
|---|---|---|
| PR #1322 (fix build SM70) | **MERGED 10-nov** (merge `9b6f88da16`, yangzhuxinyzx lo reparó y aprobó) | el fix build SM70 está en upstream main |
| PR #431 / #435 | CLOSED 02-oct | contenido absorbido por upstream; FORK-STATUS de 18-sep quedaba desactualizado |
| Issue #1465 (1.5.2 wheel TP1/TP2 crashes) | OPEN — **primer datapoint externo**: @gelim corre NVFP4+DFlash2 TP2 bien con el perfil del script (E4M3 KV); #1483 y #1424 (otros autores) también arrancan NVFP4 con `fp8_e4m3`. **Hipótesis refinada**: el crash `_layer_execution_policy` es específico de KV **e5m2** en rutas NVFP4 SM70 (las rutas cualificadas son E4M3, #1424). El crash GGUF `_apply_gguf_embedding` sigue siendo defecto aparte del loader. Triage publicado (comentario 6806493403): re-test NVFP4 con e4m3 pendiente (re-download radixark 23GB) | |
| Issue #433 (build SM70 roto en main) | OPEN pero **cerrable**: arreglado por #1322 — comentario propuesto (6806493785) | |
| Issues #505 / #488 / #430 / #1220 | OPEN, sin movimiento desde sep/oct (stale) — candidatas a re-triage o cierre cuando la 1.5.x se estabilice en SM70 | |

### Actividad upstream desde 08-nov (post-release v1.5.2 del 06-nov)

- **#1478 "qwen-tp-unified" MERGED 10-nov** — ola de commits SM70 Qwen TP/MTP: strided GDN
  output storage, budget de draft candidates, QK fusionado entre head shards, collective
  fusion en MTP shards, particiones dense head, auditoría de prefill scheduling/PLE.
  **RELEVANTE**: es la línea exacta de nuestro prod (Qwen3.8-27B TP2) — un build
  post-#1478 puede cambiar el rendimiento de prod; candidato a re-bench.
- **#1482 MERGED 11-nov**: DeepSeek-V4.1-Flash nativo PP4×TP4 en 16×V100 — WATCH (no aplica
  a 2×V100 directamente, pero confirma inversión upstream activa en SM70).
- Issues nuevas: **#1483** (TP2 KV pool exhaustion mata EngineCore en vez de encolar —
  RELEVANTE a prod: nuestra KV es 1.08M y servimos concurrentes largos), #1480 FlashStates
  (WATCH), #1423 TORCHINDUCTOR_CACHE_DIR=/tmp (WATCH menor), #1424 (rutas E4M3 cualificadas
  solo hasta 262K; Yarn 1M falla — RELEVANTE si jugamos ventanas Yarn).
- Release vigente: v1.5.2 (06-nov). No hay v1.5.3 todavía.

### Otros repos vigilados

- NVlabs/cutile-rs: sin releases en ventana (última v0.4.0, 25-sep) — NULO.
- PrismML/llama.cpp: API de releases 404 — **premise correction**: el repo/org exacto hay
  que re-verificarlo (el dato de FORK-STATUS era de la era qflash).
- signalnine/q27: push 05-nov, FUERA de ventana (08-nov→11-nov) — NULO para este sweep.
- arXiv: NULO ×2 queries (toolchain opción 1 disponible: plugin `research_papers` en sesión;
  queries "speculative decoding KV cache quantization fp8" strict/mes y amplia — 0 resultados).

### Impacto en prioridades

1. **Re-test #1465 con E4M3** (re-download radixark NVFP4 23GB + flags mínimos vs prod) —
   puede desbloquear NVFP4 en TP2 y refinar el triage upstream. ALTA.
2. **Re-bench de prod contra un build post-#1478** (ola Qwen TP unified) — posible ganancia
   decode TP2 sin tocar flags. ALTA (requiere build propio de main).
3. **A/B KV e4m3 vs e5m2 en el sprint prod** (mismo tamaño de KV, rutas cualificadas,
   mejor mantisa) — MEDIA, dependiente de 1 y 2.
4. Limpieza de issues stale propias (#505/#488/#430/#1220) cuando 1-2 aterricen. BAJA.

### Follow-up #1465 (22:00, 11-nov): hipótesis e4m3 REFUTADA — matriz limpia de 4 legs

Ventana GPU controlada (trap+gates, logs en `legs-v152-evidencia/window-e4m3-11nov/`):
wheel 1.5.2 release, TP2, coder390/NVFP4/W4A16 → **crash `_layer_execution_policy`
idéntico en e4m3-mínimo, e4m3-flags-prod, e5m2-mínimo y perfil oficial completo
(`sm70_profiles` + FLASH_ATTN_V100 + mamba align + partial-prefix-cache) con overrides TP2**.
Deltas restantes frente a los 3 boots externos (gelim/#1483/#1424): línea de build
(main post-#1478 `dev1804` vs wheel release 06-nov), variante de checkpoint
(unsloth/AWQ-ct/QUASAR vs coder390 W4A16), SXM2+NVLink vs PCIe.
Publicado en #1465 (comentario 6808152183) con tabla de legs y preguntas a gelim
(--version + modelo exacto). Prod restaurada sana tras cada ventana.

### VEREDICTO A/B 1.5.2 (12-nov, ventana eager completa): NO viable en PCIe — hang en profiling pass

Matriz definitiva en wheel 1.5.2 release, TP2, 2×V100-32GB PCIe (logs en
`legs-v152-evidencia/{ab152-full,ab152-eager}/`):

| Leg | Checkpoint | Variante | Resultado |
|---|---|---|---|
| A/B/C/D | coder390 NVFP4 (ModelOpt) | e4m3/e5m2 × flags × perfil oficial | 💥 crash instantáneo en carga (`ParallelLMHead._layer_execution_policy`) |
| E1b | unsloth NVFP4 | perfil + TP2 | pesos OK (129 s), profiling 200K OK, KV 669K, captura graphs → atasco >35 min |
| E1/E2/E3 eager | unsloth NVFP4 | DFlash2 / plain / MTP | ⏸️ HANG determinista en `determine_available_memory` (collective_rpc, >10 min, workers sin responder) |
| E4 | coder390 config-surgery | e4m3 | 💥 `lm_head.weight` ValueError (ModelOpt ≠ llm-compressor: packing de tensores incompatible) |

Correlación hardware: los 3 boots externos documentados (gelim, #1483, #1424) son
SXM2+NVLink; nuestro PCIe hang-ea en la primera pasada de GPU. Prod queda en el
sprint 1.5.1 (que sirve el mismo checkpoint + DFlash2 + e5m2 sin problema).
La vía de migración futura es: checkpoint **unsloth NVFP4** (formato que la wheel
procesa bien, incluye `model_mtp.safetensors`) + wheel con fix PCIe (pendiente
upstream; matriz y preguntas publicadas en #1465, último comentario 6825661374).

### Barrido 12-nov: TP1 discriminador imposible + contribución #1422

- **#1465**: TP1 NO es posible en V100-32GB (OOM de capacidad: 19GB pesos + ~10-12GB
  workspaces SM70 > 31.73GB, con 8K y 32K) — el hang de profiling solo es alcanzable
  en TP2. Publicado (comentario final). Queda en manos de maintainers el fix PCIe;
  ofrecida validación same-day en nuestro rig.
- **#1422**: contribuido nuestro datapoint — sprint 1.5.1 + GDN híbrido hace hit de
  prefix cache 86-97% SIN mamba-cache-mode align (comentario 6826745632). Regresión
  acotada a 1.5.2.
- **#1490** (nueva, main builds): OOB GDN prefill con align+MTP4, fix conocido por el
  reporter (STATE_BLOCKS 13→46) — WATCH, no requiere acción nuestra.
- **#1483**: 0 apariciones de KV exhaustion en 30 días de logs de prod — sin datapoint.

### VEREDICTO A/B DFlash2 en sprint 1.5.1 (13-nov): trade-off cuantificado — prod PERMANECE en throughput-mode, config flippable

Cadena de validación completa (logs en `legs-v152-evidencia/ab-dflash2-13nov/`):
sprint `1.5.1.dev91+g30dd61ae1` + coder390 + DFlash2 **ARRANCA y sirve** (boot
240-410 s, `/version` verificado en el cmdline vivo). Condiciones de formato
descubiertas por la cadena de errores: (1) SIN `--kv-cache-dtype` impuesto —
los KV scales del checkpoint → `ValueError fp8_e5m2`; (2) lm_head SIN cuantizar
para el TopK de candidatos — unsloth NVFP4 lo trae FP8 en group_0 → `ValueError`;
coder390 pasa por su ignore de 260. Lección de entorno re-confirmada: lanzar
SIEMPRE con el env file de prod (PYTHONPATH al árbol sprint) — sin él el editable
del venv resuelve el worktree `campaign-upstream-main` (código main-era).

| Métrica | Throughput-mode (prod) | DFlash2 | Δ |
|---|---|---|---|
| Single 256t | 44,6 t/s | 72,0 t/s | +62% |
| Multi6 agregado | 206,6 t/s | 168,1 t/s | -19% |
| KV pool | 1.083.582 tokens | 343.214 tokens | -68% |

El esquema KV nativo del checkpoint (`kv_cache_dtype=auto`) cuesta 3,2× por token.
Con agentes long-context concurrentes (200K), un pool de 343K rompe el servicio
(una sola petición de 200K = 58% del pool). Config DFlash2 preservada flippable:
`mode-throughput.conf.dflash2-20261113` (flip = cp + daemon-reload + restart, ~4 min).
Prod restaurada y verificada (health 200, KV 1.083.582, smoke OK).

### Barrido 14-nov: RELEASE v1.5.3 (publicada HOY 13:44 UTC) — MTP4 nativo 27B SIN draft model — nueva vía de migración

- **MTP4 nativo para 27B**: `--speculative-config '{"method": "mtp", "num_speculative_tokens": 4}'`
  — sin draft model, todas las rutas de aceleración automáticas. Upstream (relojes
  default 877 MHz / 300 W — NO comparables 1:1 con nuestro rig 200 W / 2×V100 PCIe):
  MTP4 single 293 / 8-conc 1072 / **KV 1.598.295 (+22% vs DFlash2 1.308.270)**;
  DFlash2 single 426 / 8-conc 1120; Flash-Next+MTP4 single 224 / 8-conc 584;
  multi-request por paso: MTP4 28,4 ms vs DFlash2 42,2 ms (8K×8).
- **Elimina el trade-off del DFlash2 que medimos el 13-nov**: especulación SIN
  draft externo y con KV MAYOR, no menor. Nuestro checkpoint unsloth ya trae
  `model_mtp.safetensors`.
- Ola SM70 dentro de la release: E4M3-q8 legacy route (#1505), grouped-verify
  48-row q6-q8, Flash-Next tail checkpoints (#1500), capability checks trazables
  en modelos compilados (#1498), bare-serve GDN split-copy (#1496),
  encoder-cache-spec (#1494). PRs abiertos: #1513 (Marlin helpers), #1508 (fused
  GDN verify), #1507 (Marlin bias SM70), #1501 (MTP HC prefill fuera del grafo).
- Nuestros issues: **#1465 OPEN** (12 comentarios, última 12-nov) · **#433 OPEN**
  (3, 11-nov) — 72 h sin movimiento de maintainers. **Implicación #1465**: los
  fixes de capability/compiled-models de la 1.5.3 son candidatos directos a curar
  el hang PCIe de profiling; procede comentar en la issue y ofrecer validación
  same-day con la matriz.
- Fork propio: issues deshabilitadas (0 abiertas ✓); pushes 18-sep (esperado).
- Nulls: q27 sin push en ventana (v0.14.8 Latest 05-nov, ya conocida);
  PrismML/llama.cpp 404 (sucesor PrismML-Eng vivo, línea cerrada); cutile-rs
  v0.4.0 archivado. Papers: Agrawal et al. "On Evaluating Performance of LLM
  Inference Systems" (10-nov, DOI 10.1145/3815789.3827963) — RELEVANTE para el
  protocolo de bench del re-test (valida multi-fase; sugiere métricas extra).

### VEREDICTO re-test 1.5.3 (15-nov, release del día): hang PCIe PERSISTE — sellado con matriz definitiva

3 ventanas (logs en `legs-v153-evidencia/`), unsloth NVFP4 + MTP4 nativo (`{"method":"mtp","num_speculative_tokens":4}`),
TP2 200K, entorno limpio (post-swap, gates de VRAM real):

| Leg | Variante | Resultado |
|---|---|---|
| v153-a | default | FAIL en el NUEVO check de arranque de 1.5.3 (free VRAM ≥ util×total: 21,08 < 28,56 GiB) — VRAM de prod liberándose async tras SIGKILL; harness corregido con `memory.used` real |
| v153-b | gates de VRAM real (0M/749M al boot) | pesos OK (**18,1 GiB**), torch.compile OK → **HANG en `determine_available_memory`** (`collective_rpc`, "No available shared memory broadcast block" ×15) |
| v153-c | + `NCCL_P2P_DISABLE=1`, budget 25 min | mismo hang, mismo punto |

Los fixes de capability/compiled-models de la release (#1498/#1496/#1494) **no curan** el defecto PCIe TP2.
Matriz publicada en #1465 (comentario 6903060634) con oferta de validación same-day. **Prod permanece en el
sprint 1.5.1** (throughput-mode; sirve el mismo checkpoint + DFlash2 sin problema). La migración a la línea
1.5.x queda bloqueada por el hang hasta fix upstream — re-test inmediato garantizado en este rig.

### Barrido 17-nov: #1422 CERRADA con fix upstream — "it was our bug, not your configuration"

- **#1422** (regresión de prefix cache que reportamos): cerrada por yangzhuxinyzx el 13-nov — root cause era upstream,
  arreglada en **#1492** (main `43d2c0897`). Nuestro datapoint (hit 86-97% sin align en sprint 1.5.1) ayudó a acotarla.
- **Audit batch #1527 (16-nov): 34 PRs mergeados a main**, entre ellos `b73ac024` (recover stale partial-prefix hit —
  misma familia), drift recovery callable, recuperación multimodal, BA verify policy en mixed GDN fastpath.
- Commits SM70 en ventana: `8a97204f` **[Perf][SM70][Qwen3.8] decode-output 64-token prefix cache**; `2d05ba9d`
  spec-decode structured-output. PRs SM70 abiertos: #1543 (BF16 PLE disk offload), #1535 (hold workspace block-FP8
  solo con graphs cap), #1528 (FlashAttnV100 fallback FP8 bridge).
- v1.5.3 sigue Latest: **la 1.5.4 acumula** (batch + robustez) — próximo objetivo de re-test cuando cure el hang
  PCIe de #1465 (nuestro comentario 6903060634 del 15-nov sigue sin respuesta).
- NUEVOS vigilados (del deepresearch 15-nov): **dg1kjd/sglang-sxm2** (pushes 13-14 nov: soporte Qwen3.8-Flash-Next +
  fixes Claude Code/Anthropic keepalive — WATCH→RELEVANTE-lite) y **haohervchb/sglang-V100** (Docker v5.2 del 11-nov).
- Nulls: fork propio (sin cambios), q27 (05-nov), cutile-rs (archivado). Papers: Kimi K3 (delta attention industrial)
  WATCH-lite; arXiv 429, fallback OpenAlex.

### Decisión 18-nov (Joker): #1492 reservado para la campaña de la siguiente prueba

- El bug de #1422 **NO afecta a prod en la práctica**: con TP2 la geometría anida en 832
  (atención = draft = mamba) y el prefix cache acierta el 93,3 % (16,3M queries / 15,2M hits
  desde el boot del 17-nov). El caso roto del reporter es TP4 (1664 vs 1648 → lcm 171.392).
- **Prod NO recibe el workaround** (`--block-size/--mamba-block-size 2048`): orden Joker del
  18-nov — reservamos el fix #1492 (43d2c0897) para la campaña de la siguiente prueba.
- **Pendiente de campaña**: incorporar #1492 al re-test de la línea 1.5.x/1.5.4 (trae la
  geometría oficial 2048/2048 para SM70 híbrido + warning de arranque si los bloques no
  anidan). Ojo: el `origin/main` local está stale — el pull del upstream es paso de campaña.
- Riesgo aceptado en la interim: geometría implícita frágil — un cambio de TP size o dtype
  del drafter podría desanidar el redondeo sin aviso (el warning llega con el fix).

### Release v1.5.4 (20-nov 04:51, 61 PRs / 157 commits) + revisión de flags/env que nos afectan + pack repomix

- **v1.5.4 salió HOY** (wheel cu128 cp312, 293 MB; commit `1fa9c438bc`). Su rig de medidas: 4×V100-SXM2 TP4 a 300 W.
- **Flags/env NUEVOS o cambiados vs nuestra 1.5.1.dev91** (revisión completa 20-nov):
  - `--kv-cache-dtype int8_per_token_head` = NUEVO DEFAULT (#1552, INT8 sin pérdida de score); su receta 27B lo pasa explícito. Nuestro `fp8_e5m2` queda superado; `fp8_e4m3` opcional para single-request (-0,9 ms/paso).
  - `--mixed-prefill-step-latency-ms 0`, `--partial-prefix-cache`, `--prefix-cache-retention-interval 8192`, `--enable-prompt-tokens-details`, `--default-chat-template-kwargs` — flags nuevos en su receta 27B oficial.
  - Env nueva: `VLLM_1CAT_ADAPTIVE_MTP=auto` (EntMTP dinámico 2-5 drafts en SM70 con num_speculative_tokens=5).
  - **Separación prefill/decode y partial prefix cache son DEFAULT del engine** (#1525) — nuestro O2 queda cubierto sin flag. `--prefill-schedule-interval` sigue SIN existir como CLI.
  - `--max-num-batched-tokens 4096` es su receta oficial 27B (nuestro O2 validado upstream).
  - Wheel sin nvcc: FlashQLA GDN prefill usa kernel precompilado (sin pérdida funcional); con nvcc compila a la primera.
- **Bloqueos de nuestro rig SIGUE ABIERTOS**: #1465 (init crash TP2 2×V100, regresión vs 1.5.1), #1522 (Flash-Next vacío a C8), #719 (auto-round degenerado). Y 1.5.4 **NO testeó TP2** («本次没有做：双卡（TP2）») ni Docker en limpio — nuestro re-test TP2 es la prueba que falta.
- **Fuente de verdad del repo**: pack repomix de la v1.5.4 generado (587 ficheros, 2,77M tokens, 10,4 MB) en `/srv/build-1cat/repomix/1cat-vllm-v1.5.4.xml` (docs/ completos + root md + vllm/config + arg_utils). Regenerar tras cada release:
  `git worktree add /srv/repos/1Cat-vLLM-worktrees/<ver> <tag> && npx repomix --include "docs/**/*.md,*.md,vllm/config/**/*.py,vllm/engine/arg_utils.py" --style xml --output /srv/build-1cat/repomix/1cat-vllm-<ver>.xml <worktree>`
  Worktree v1.5.4 en `/srv/repos/1Cat-vLLM-worktrees/v1.5.4` (tag traído del upstream GitHub — el origin local es SabaTech-dev y NO tiene los tags de release).
- **Re-test en marcha**: imagen Docker construida con el Dockerfile oficial del bundle 1.5.3 + wheel 1.5.4 (tag `1cat/vllm-v100:1.5.4`), ventana con plain/MTP4/DFlash2-7 TP2 sobre nuestro coder390 NVFP4 con la receta oficial adaptada (INT8 KV, geometría anidada, partial prefix cache). Sonda usage-exacto, rollback garantizado.

### Re-test v1.5.4 en nuestro rig (20-nov tarde/noche): NO SERVIBLE con nuestro checkpoint — crash del profiling multimodal

- Imagen Docker construida con el Dockerfile oficial (bundle 1.5.3) + wheel 1.5.4 (`1cat/vllm-v100:1.5.4`, conservada).
- **RCA**: el worker muere a los ~100 s en la inicialización — `ValueError: Failed to apply Qwen3VLProcessor on data={'text': '<|vision_start|><|image_pad|><|vision_end|>'} ... Found 1 <|image_pad|> tokens in the text but no images were passed` — el generador de prompts de profiling multimodal de 1.5.4 emite el placeholder de visión y llama al Qwen3VLProcessor SIN la imagen. Nuestra prod 1.5.1 con el MISMO checkpoint no lo sufre.
- Contramedidas probadas y fallidas: quitar `image` de `--limit-mm-per-prompt` (receta oficial exacta) ✗; `--language-model-only` ✗ (muerte a los 20 s, error distinto); sin `--mm-processor-kwargs` ✗.
- **No es el empaquetado ni los flags: es la vía de profiling multimodal de 1.5.4 con nuestro pack coder390 NVFP4 en TP2** (upstream probó TP4 con el pack Unsloth NVFP4 y NO testeó TP2 ni Docker en limpio — lo dice la propia release).
- **Prod permanece en 1.5.1** (cuarta confirmación de que la línea 1.5.x sigue sin servir para nuestro rig sin trabajo: #1465 hang TP2, #1522 vacíos C8, este crash de profiling). Datapoint útil para upstream: repro mínimo = nuestro checkpoint + receta oficial 27B en TP2.
- La imagen Docker y el wheel quedan conservados para el siguiente intento cuando upstream cure el profiling (o para portar el fix a nuestro fork).

### Datapoint publicado en upstream (20-nov): #1555

- Nuestro re-test 1.5.4 publicado como comentario en el issue **#1555** (duplicado exacto encontrado en la búsqueda formal: mismo error, mismo trace, reporter con TP4 PCIE + 1.5.3): https://github.com/1CatAI/1Cat-vLLM/issues/1555#issuecomment-7044520672
- Aportado: confirmación en **v1.5.4 wheel** (el issue era 1.5.3), TP2 SXM2 (ellos TP4 PCIE), **transformers 5.23.0** (confirma la banda ≥5.15), y el **test del workaround `mm_processor_cache_gb=0` = FALLA** en nuestra config (los workers se cuelgan en shm_broadcast durante la init en vez del ValueError rápido — modo de fallo nuevo no documentado).
- Enlace permanente para la campaña 1.5.x: cuando cure esto (+#1465 hang TP2), el re-test tiene receta lista.

### Lead nuevo (23-nov, revisión squibloads/vllm-pcie-allreduce): prod TP2 despacha solo PYNCCL — el custom AR de TP2 no está admitido

- Repo revisado a petición de Joker (squibloads/vllm-pcie-allreduce): parche para que el push kernel SM70 de 1Cat corra sobre PCIe P2P a **TP4** (75,9→91,5 tok/s Flash-Next en su box 2+2). **NO aplica a nuestro TP2** («Not covered: TP sizes other than 4»).
- Verificado en nuestro rig: topología GPU0-GPU1 = **PHB** (PCIe por host bridge, SIN NVLink activo pese a ser SXM2), P2P writes/reads **OK**, sin ACS, IOMMU passthrough — prerrequisitos P2P cumplidos.
- Hallazgo: el boot de prod (23-nov 14:43) despacha `Using ['PYNCCL'] all-reduce backends` — sin CUSTOM_ALLREDUCE. Pero el código del build (custom_all_reduce.py:214) admite world_size ≤ 2 aunque no haya full-connectivity (`if world_size > 2 and not fully_connected`). Discrepancia = lead de investigación: ¿por qué el custom AR no entra en el dispatch TP2? Si se admite, latencia de decode TP2 mejoraría (NCCL ~16 µs vs kernels custom 5-13 µs por mensaje a tamaños de decode, según mediciones del repo).
- Contexto histórico: #652 (cerrada 31-oct) — deadlock del custom_all_reduce SM70 TP2 venía de las wheels precompiladas; nuestro prod es build fuente, así que el riesgo del deadlock histórico no aplica igual.
