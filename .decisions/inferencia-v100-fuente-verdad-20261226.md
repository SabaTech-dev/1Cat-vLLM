# Decisiones — Fuente de verdad de inferencia en Tesla V100 e integración del megahilo de r/v100

- Date: 2026-12-26
- Goal: que el conocimiento del ecosistema de software para V100 (sobre todo inferencia de LLM) tenga una fuente de verdad propia y se mantenga, sin cargar el barrado diario con lo que no nos afecta.
- Log path: este fichero (`/srv/repos/1Cat-vLLM/.decisions/inferencia-v100-fuente-verdad-20261226.md`).
- Regla de Joker (literal, 26-dic-2026): «Siempre usa @grill-me para las decisiones que sean para mi».

## Verified facts

- No existe un documento canónico del ecosistema V100; la fuente de verdad operativa es la lista de 17 repositorios de la skill `upstream-sweep` más los barrados diarios — evidencia: tabla «Nuestro conocimiento hoy frente al hilo» del informe `reports/research/2026-12-26-reddit-v100-megathread-inferencia.md` (§6); no hay `FORK-STATUS` en `docs/` de la campaña; comprobado 2026-12-26.
- El megahilo de r/v100 (post principal de `u/Trademarkd`, 23-dic-2026 19:13:47 UTC) es un índice moderado de proyectos V100 y SM70: 64 URLs de GitHub (63 repositorios y una rama) y dos herramientas Nsight; 66 entradas verificadas una a una contra la API de GitHub el 26-dic-2026; taxonomía `[SM70 Focused | Supported | Unverified]` y advertencias (la compatibilidad no garantiza rapidez; validar ECC y estabilidad antes de atribuir ganancias a nvdriver; el moderador desaconseja Strata por problemas de calidad ligados a benchmarks) — evidencia: informe §2, §3 y §5; leído íntegro por `https://embed.reddit.com/r/v100/comments/1ys1jbd/`.
- Cobertura frente a nuestra lista: 14 entradas ya vigiladas, 12 relacionadas y 40 nuevas — evidencia: informe §3 (columna «Cobertura»).
- Ocho nuevas encajan con 2× V100 de 32 GB: `dg1kjd/sglang-sxm2` (Muse Glimmer en 2× o 4× de 32 GB, PCIe sin probar; activo el 23-dic), `plus1998/NInfer-V100-Duo`, `huangserva/ninfer-v100-tpx` (TP2 con NCCL o memoria fijada del host), `drcain1/ninfer-volta`, `guoqingbao/xinfer` (wheel `70` con NVFP4 y KV de baja precisión), `fishlikeX/sm70-attn` (kernels D256 para SM7.0, DFlash2, multimodal, Muse Glimmer, TP2 NVLink; activo el 25-dic), `1115714829/llama.cpp-v100` (Qwen4-35B-A3B con MTP; binario con sm70) y `ai-bond/flash-attention-v100` — evidencia: informe §3 y §3.1.
- `tuxKOH/firefly` es el nuevo nombre de `tuxKOH/ninfer-v100xN`, que ya vigilamos con el nombre anterior — evidencia: `gh api repos/tuxKOH/ninfer-v100xN` devuelve `full_name: tuxKOH/firefly` (barrido del 26-dic) e informe §3.
- Betelgeuse es `Betelgeuse-AI/Betelgeuse` (MIT, C++ sobre llama.cpp, v0.10.1 del 21-dic-2026, último push 26-dic): sin soporte sm_70 ni TP2, validado sólo en RTX 3060 (SM86) con CUDA 13 — evidencia: API de GitHub y README (barrido del 26-dic, §2.13); informe §4. Añadido a la skill `upstream-sweep` el 26-dic por orden de Joker (cambio en el fichero, sin confirmar).
- Los 35 comentarios del hilo no se pudieron leer: Reddit devuelve 403 con desafío JavaScript en www, old, api, oauth y `.json`; PullPush vacío, Arctic Shift error 500, mirrors 403/410/429 — evidencia: informe §2. La vía usada en este host para Reddit es la sesión del navegador del dueño (skill `social-reach-30d`: `browse` más `import`, sin cookies en disco), según `SESSION-STATE.md` (aviso del 25-dic).

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-26 | ¿Cómo integrar la información del megahilo en nuestra fuente de verdad de inferencia en V100? | «Documento canónico y vigilancia (Recommended)» | Una fuente de verdad única y navegable para el ecosistema V100, sin cargar el barrado diario con 40 repos |
| D2 | 2026-12-26 | ¿Se completan los 35 comentarios del hilo leyéndolos con la sesión del navegador del dueño? | «Leerlos con tu navegador (Recommended)» | El índice incompleto puede dejar fuera lo pertinente para dos V100; el coste es abrir un solo hilo en modo lectura |
| D3 | 2026-12-26 | Cierre de la ronda: ¿confirmas las dos decisiones, los supuestos y el orden de ejecución? | «Confirm and execute (Recommended)» | Ambas opciones son las recomendadas; todos los cambios son locales y reversibles |

Ejecución iniciada hacia las 14:15 UTC y cerrada a las 14:31 UTC del 26-dic-2026: las dos decisiones ejecutadas.

## Assumed defaults

Reversibles e internos; tomados sin preguntar. Se vuelven a listar al cierre.

- Corregir en la skill `upstream-sweep` el nombre `tuxKOH/ninfer-v100xN` por `tuxKOH/firefly`: es un dato ya vigilado que ha cambiado de nombre.
- El informe del research se queda en `~/.openclaw/workspace/reports/research/`, donde este host guarda los informes de investigación.
- Betelgeuse permanece en la vigilancia con el veredicto de «no candidato hoy».

## Out of scope

- Probar, compilar o adoptar cualquiera de los motores del índice: decisión aparte por motor, con ventana de banco y puerta de tráfico.
- Cambiar la producción `:8009` o su fallback.
- Vigilar a diario los 40 repositorios nuevos que no encajan con 2× V100.

## Execution order

1. **D2, hecha (14:30 UTC).** Los 35 comentarios del hilo, leídos con el navegador del dueño (pestaña de lectura, una página, cerrada al terminar). El navegador los mostró traducidos: se citan como traducción. Aportan: el propio dueño contribuyó al megahilo (`llama.cpp-v100`, `tuxKOH/firefly`, FBR-RAM-Downloader); una advertencia del moderador contra `github.com/ProprietaryLegal` («PLI Labs»: bifurcación no autorizada de 1Cat que no funciona); el debate de colectivas por RAM del host frente a pares (P2P), que confirma la configuración de jokerserver; un hilo enlazado y no leído («Uplift for everyone on 1cat without 4x nvlink»); y un repositorio nuevo (`cronos3k/volta-tensor-vulkan`). Detalle con enlaces permanentes: informe, sección 9.
2. **D1, hecha (14:31 UTC).** Documento canónico `/srv/llm-models/ninfer-coder390/docs/inferencia-v100-ecosistema.md` (149 líneas: posición de jokerserver, taxonomía y advertencias, catálogo de 66 entradas, lectura frente a 2× V100, Betelgeuse, añadido de los comentarios, fuentes), commit local `56fc3c9`.
3. **D1, hecha.** Skill `upstream-sweep`: bloque nuevo «Tier 1c: ecosistema del megahilo de r/v100» con nueve repositorios (los ocho pertinentes y `cronos3k/volta-tensor-vulkan`), vigilancia semanal; nombre corregido de `tuxKOH/firefly`; revisión semanal del documento canónico en la curaduría; lecciones del 26-dic. Cambios en el fichero, sin confirmar.
4. **D1, hecha.** Punteros: `MEMORY.md` (sección 1CatRT; sin confirmar) y skill `1cat-v2` (directorio ignorado por git, sin commit).
5. Cierre: este registro, memoria y ficha de estado.

Pendiente fuera de esta ronda: leer el hilo enlazado «Uplift for everyone on 1cat without 4x nvlink» (requiere otra página del navegador del dueño); confirmar y subir la skill cuando el dueño lo ordene.
