# Decisions — Pendientes de 1CatRT: motor de :8009, PR upstream y Muse con visión

- Date: 2026-12-21
- Goal: decidir, con datos actualizados y casos reales, qué motor y qué topología sirven `:8009` a partir de ahora, si aportamos el PR del carril Mini-PD por PCIe y qué papel tiene Muse-Bzzimmy con visión. Termina cuando cada decisión tenga respuesta del dueño y una orden de ejecución.
- Log path: /srv/repos/1Cat-vLLM/.decisions/pendientes-1catrt-20261221.md
- Petición del dueño (21-dic-2026, literal): «Vamos con todo lo pendiente, investiga primero bien a fondo con datos actualizados ahora mismo y casos reales y vamos a tomar decisiones.»

## Árbol de decisiones

```
D1  Topología de producción (raíz)
 ├─ D2  Base del binario de Qwen4 en 1CatRT (si D1 deja a Qwen4 en 1CatRT)
 ├─ D3  PR upstream del carril Mini-PD por PCIe para Qwen4 TP2
 │   └─ D6  Firma y licencia de los commits (si D3 es sí)
 └─ D4  Papel de Muse-Bzzimmy con visión (hijo de D1)
     └─ D5  Ventana de cierre de los puntos abiertos de Muse (si D4 lo usa)
D7  Arnés de banco: tiempos límite y presupuestos (reversible, asumido)
D8  Custodia y limpieza de artefactos (reversible, asumido)
```

## Verified facts

Cada uno con su evidencia, para que se pueda reponer sin preguntar.

- La variante «producción + arreglos CUDA de decode» equivale a producción en A-B-A-B: puerta PASS con 0 fallos, banco de 249 de 203 a 209, flujo único 285,1 frente a 284,6 tok/s, 6 flujos 524,5 frente a 520,2, mixto 330,6 frente a 326,3; único indicio +5,0 % en decode a 24k, dentro de la dispersión de la propia referencia (±3,1 %) — evidence: ventana `legs-opciones-20261221T152015`, informe `~/.openclaw/workspace/reports/bench/2026-12-21-ab-prodcuda-y-muse-vision.md`, checked 2026-12-21.
- Producción sirve hoy la variante «fix W2» (base `72fbcb690` + #1905 + #1874 + fix #1950): 299 tok/s a un flujo, 525 a seis, 1.404.688 tokens de caché KV; VRAM por tarjeta 31.895 de 32.768 MiB, unos 870 MiB libres — evidence: skill `1cat-v2` y `nvidia-smi --query-gpu=memory.used,memory.total`, checked 2026-12-21 17:25 UTC.
- `main` al tip apaga el carril Mini-PD en TP>1 por PCIe (`tp_size > 1 && !all_p2p`), y en esta caja eso cuesta un 31 % en tráfico mixto (219 frente a 317-340 tok/s) — evidence: `crates/onecat-plan/src/lane.rs:132-136` en `upstream/main`; `reports/bench/2026-12-20-ab-opciones-main1950b-yanauto-w2fix-muse.md:83-84`, checked 2026-12-20.
- Muse-Glimmer solo lo sirve 1CatRT desde #1954 (texto) y #2001 (visión); el binario de producción no puede servirlo. El único binario de la caja con Muse y visión es `main@077a61a352` (`/srv/build-1cat/build-v2/out-maintip-20261221`) — evidence: `git merge-base --is-ancestor 9b578d62b1 077a61a352`, checked 2026-12-21.
- Muse-Bzzimmy con visión en TP2: torre cargada, control de visión 12/12, estrés de visión correcto, 248/249, 140 y 410 tok/s, capacidad 3.015.760 tokens. Abiertos: humo con 8 imágenes y 96 tokens; TTFT de 119 s a 131k de contexto; charla simple de 10 s por razonar — evidence: misma ventana, pata `onecat-v2-maintip-muse-vision`, checked 2026-12-21.
- Qwen4-35B-A3B NVFP4 no cabe de forma útil en una sola V100 con 1CatRT: 23,70 GiB de pesos (`rank0` 13,14 + `rank1` 10,56), estados GDN dimensionados por rango y coste por token de caché al doble; 28,70 GiB antes del scratch frente a 28,56 utilizables — evidence: `packs/qwen4-35b-uncensored-nvfp4-tp2`, `qwen4_budget.rs` (`gdn_k_local = linear_num_key_heads / tp`), `config.json` del modelo; addendo 10.5 de `reports/research/2026-12-21-dos-modelos-dos-gpu-qwen4-muse-viabilidad.md`, checked 2026-12-21. Es cálculo, no medida: falta `onecat plan --tp 1`.
- lapilli-v100 sirve Qwen4 en una sola V100: 138,6 tok/s a un flujo y 204,2 a seis, medidos con el pack base (no el sin censura); el sin censura exige convertir el checkpoint (89 GB de espacio pico, tiempo sin documentar); DFlash2 falla en V100 y hay que usar MTP; el health responde 200 con `loaded:false` durante la carga — evidence: `reports/bench/2026-12-16-duelo-lapilli-vs-1cat.md:24-32,74-77`, checked 2026-12-21.
- ninfer-all sirve Qwen4 en una sola V100 a 71 tok/s con NVFP4 (60-80 tok/s agregados a seis flujos) y no tiene Muse — evidence: `/srv/llm-models/ninfer-coder390/docs/qwen4-performance.md:834-845`; `src/models/registry.cpp:8-41`, checked 2026-12-21.
- El PR del carril por PCIe para Qwen4 TP2 es viable: decenas de líneas en `plan.rs` sobre `main` + #1977; 10-14 horas, 3-4 compilaciones y 3-4 ventanas. Exige licencia `MITNC-1.0`, `git commit -s`, revisión humana línea a línea y divulgación de IA; el `AGENTS.md` del repo exige `Co-authored-by:` y la regla global del dueño prohíbe la atribución de IA — evidence: `reports/research/2026-12-21-minipd-pcie-qwen4-tp2-viabilidad.md`, checked 2026-12-21.
- Conmutar `:8009` entre dos motores cuesta de 108 s a 2 min 27 s con `switch-engine.sh`, que cambia el fichero de unidad de la misma unidad (`onecat-vllm-prod.service.v1|v2`), con vuelta atrás automática; se niega si la unidad instalada no coincide byte a byte con uno de los dos ficheros — evidence: `~/services/onecat-v2-prod/switch-engine.sh:1-40`; `/srv/llm-stack/2026-12-20-conmutacion-8009-a-apifix-w2fix.md`, checked 2026-12-21. Arranques medidos: Qwen4 80-101 s, Muse 70 s.
- El arnés corta la validación extensa a los 300 s: los pasos `kv` y `soak` no se han ejecutado en 12 patas de las ventanas del 20 y 21-dic (código 124) — evidence: `run-opciones-2026122{0,1}T*.log`, líneas «comprobacion posterior 2 terminada con codigo 124», checked 2026-12-21.
- Upstream desde el tip de esta mañana (`077a61a352`) solo ha fusionado #2044 (caché KV por niveles en RAM del host), a las 12:33 UTC — evidence: `git log 077a61a352..upstream/main` en `/srv/repos/1Cat-vLLM`, checked 2026-12-21 17:21 UTC.

- Un tercero sirve Qwen4-35B NVFP4 en TP1 sobre una sola V100-PCIe de 32 GB con onecat 2.0.1, pero en configuración constreñida: `--kv-codec tq4_nc --max-concurrency 1 --gpu-memory-util 0.92 --hicache-gb 8 --max-context 250000 --prefix-state-vram-ratio 0.55`; decode de 178 tok/s (4 corridas), prefill de 3,3 a 4,3k tok/s, TTFT en frío de 16,8 a 31,1 s y en caliente de 26 a 93 ms — evidence: issue `1CatAI/1CatRT#2008` (`gh issue view 2008`), checked 2026-12-21 17:40 UTC. Matiza el hecho anterior: Qwen4 en TP1 cabe con concurrencia 1 y caché KV a 4 bits; ese códec dio 197/249 en nuestras pruebas del 17-dic (skill `1cat-v2`).
- lapilli-v100 v0.16.0-v100.1 (21-dic 10:16 UTC): el borrador DFlash2 de Qwen4 funciona en una V100 (298 tok/s en JSON frente a 186 con MTP, en una V100); `--gpu-mode split` (dos V100 en línea) lee prompts largos 1,8 a 2,1 veces más rápido; varias respuestas a la vez: ocho respuestas de Qwen3.6-35B-A3B en una V100, 586 tok/s juntos frente a 172; por defecto una respuesta cada vez también en Linux (`--max-running N`). Solo publica binario para Windows. Nuestro repositorio local está en `5e0c7193` (13-dic) de nuestro fork `SabaTech-dev/lapilli-v100`; upstream `chris83-dev/lapilli-v100` va por `255981ea` (21-dic) — evidence: `gh release view v0.16.0-v100.1 --repo chris83-dev/lapilli-v100`; `git -C /srv/repos/lapilli-v100 log -1`, checked 2026-12-21.
- Según el barrido upstream (no comprobado punto por punto por el orquestador): #1977 y #1907 abiertos, en conflicto y sin revisiones; ninguna respuesta de maintainers a nuestros comentarios en #1937, #1938 y #1940; #2007 abierta y sin PR de corrección; Muse-Glimmer en 1x V100-PCIe-32GB sin borrador da 27-43 tok/s con unos 286 bloques de caché (≈4,5k tokens), según el autor de #2007; #2044 (fusionado) trae la caché KV por niveles en RAM y en dos V100 con NVLink acelera el segundo turno de Muse TP2 de 35,32 s a 4,19 s; ninfer (#920): Qwen4 NVFP4 en 1x V100-SXM2, decode ≈104 tok/s.

- #1977 y #1907 están abiertos, en conflicto con `main` (`mergeable_state: dirty`) y sin revisiones — evidence: `gh pr view 1977|1907 --repo 1CatAI/1CatRT`, checked 2026-12-21 17:50 UTC.
- Uso real de `:8009` en los últimos 7 días (Prometheus, consultadas por el orquestador): 10.510 peticiones de chat, de las que unas 960 al día son la sonda de TTFB (40 por hora); por LiteLLM 5.473: `OpenAI/Python` 2.570, OpenCode CLI 1.934, ZCode 675, `Python-urllib` 259, `freefall` 31; sin tráfico de OpenClaw, Alfred ni bots de Telegram; máximo de 8 peticiones en curso, y 4 o más solo el 0,6 % del tiempo; unos 44.900 tokens de prompt de media por petición con 90,2 % de acierto de caché de prefijos; utilización de la caché KV mediana 0 y máxima 0,62 — evidence: `sum(increase(onecat_http_requests_total{endpoint="chat_completions"}[7d]))`, `sum by (user_agent)(increase(litellm_deployment_total_requests_total{api_base="http://127.0.0.1:8009/v1"}[7d]))`, `avg_over_time((onecat_requests_running >= bool 4)[5d:1m])`, `sum(increase(onecat_prefix_cache_hits_total[7d]))/sum(increase(onecat_prefix_cache_lookups_total[7d]))`, `max_over_time(onecat_kv_cache_utilization[5d])`, checked 2026-12-21 18:05 UTC.
- Latencia por LiteLLM en 7 días (4.849 peticiones): TTFT p50 1,06 s y p99 90,0 s; duración p50 5,45 s, p90 28,2 s y p99 179 s. Errores: 24 de 10.697 (0,2 %), ningún 5xx, ningún 429. Sin reinicios por fallo (`NRestarts=0`). Paradas planificadas por ventanas de banco: 9 en los días 20 y 21, unos 260 minutos. Sin tráfico de visión de usuario (las 12 peticiones con imagen de 72 h son sondas de arranque) — evidence: `histogram_quantile` sobre `litellm_llm_api_time_to_first_token_metric_bucket` y `litellm_request_total_latency_metric_bucket`; `sum by(status)(increase(onecat_http_requests_status_total[7d]))`; `systemctl show onecat-vllm-prod.service -p NRestarts`; diario de la unidad, checked 2026-12-21 (lectura del subagente; TTFT p50 y p99 re comprobados por el orquestador).

- Pregunta del dueño (D3): si lo del carril por PCIe pasa solo con Qwen4 o con más modelos. Respuesta con el código: no es exclusivo de Qwen4; la condición es de topología. En `lane.rs` el `disabled_reason` apaga el carril para cualquier modelo que lo tenga cuando `tp_size > 1 && !all_p2p` («TP={tp_size} Prefill Lane requires full-mesh NVLink P2P topology»), antes de las ramas por familia. Las familias con carril en `main` son `Qwen4Moe`, `Qwen35Dense` y `Mistral5` (`lane.rs:222` y `:237`); las demás (Muse-Glimmer, Qwen3.8-27B, Gemma 4…) no se ven afectadas porque no tienen carril. Flash-Next solo lo tiene por el PR abierto #1977 (TP4, con `--pcie-prefill-lane`). Consecuencia: un PR nuestro podría plantearse de forma genérica (tres familias en TP2 por PCIe) — evidence: `git show upstream/main:crates/onecat-plan/src/lane.rs`, líneas 109-140, 222, 237, 288 y 326, checked 2026-12-21 18:30 UTC.
- Nueva orden del dueño (en la respuesta a D1): seis deep research, uno por enlace (PolyStrata, RustingStrata, lapilli-v100, ninfer-all, ninfer-v100xN, exllamav3 PR #404), sobre la viabilidad de servir un modelo en cada GPU «de manera eficiente», «necesitamos estimaciones y datos». Briefing común: `/srv/llm-stack/2026-12-21-briefing-un-modelo-por-gpu.md`; informes en `~/.openclaw/workspace/reports/research/2026-12-21-un-modelo-por-gpu-<motor>.md`. D1 queda provisional hasta tenerlos; D2 (base del binario) queda como está por la respuesta a D1 y se lista como supuesto en el cierre.

- `ninfer-all` upstream sí sirve Muse-Glimmer 1.5: `docs/models.md` (tip `babf34efad`, 21-dic 13:06 UTC), sección «Muse Glimmer 1.5», con artefactos `WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all` y su versión Uncensored (17,98 GiB, torre de visión, DFlash2) y un LoRA conmutable de OpenUncensored. Nuestro clon local (`7bc7a20de`, 17-dic) es anterior y no lo tiene — evidence: `gh api repos/iamwavecut/ninfer-all/contents/docs/models.md`, checked 2026-12-21 19:10 UTC.
- El checkpoint de Qwen4 de producción no es el de `dealignai`: 11 shards con los mismos nombres y ningún tamaño igual. Su origen es RadixArk (NVFP4) más la dirección de OpenUncensored, ambos Apache-2.0; la licencia `dealignai-community-v0.3` no aplica — evidence: comparación de bytes con `https://huggingface.co/api/models/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4/tree/main`; `model-root/README.md` líneas 150-157, checked 2026-12-21 19:10 UTC.

- Seis informes entregados (solo lectura) y síntesis en `~/.openclaw/workspace/reports/research/2026-12-21-un-modelo-por-gpu-sintesis.md`. Cifras por motor en una V100: lapilli-v100 v0.16 mide 146-151 tok/s en conversación y 297-298 en JSON con Qwen4 (autor, 300 W) y no sirve Muse; ninfer-all mide 71-67 con Qwen4 y 52,6-47,8 con Muse con DFlash2, y publica `WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all` (17,98 GiB, Apache-2.0, visión y DFlash2); RustingStrata lista Volta (sm_70) y Muse Glimmer 1.5 en su README y permite uso comercial con atribución; PolyStrata no tiene medida de Qwen4 en V100; ninfer-v100xN solo en TP2/TP4; exllamav3 PR #404 abierto desde el 24-sep, en conflicto, sin revisiones y parado desde el 8-oct — evidence: `gh pr view 404 --repo turboderp-org/exllamav3`; `gh api repos/RustingStudio/RustingStrata/contents/README.md`; `gh api repos/chris83-dev/lapilli-v100/contents/README.md`; Hugging Face API `models/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all`, checked 2026-12-21 19:30 UTC.

- A petición de Joker (antes de confirmar el cierre) se revisaron `https://huggingface.co/WaveCut/models` y la búsqueda «basalt» de Hugging Face. WaveCut publica 222 modelos, con artefactos `NInfer-all` listos para Qwen4-35B-A3B (`UD-IQ4_XS` 20,16 GiB, `GSQ-RCO-IQ3_XXS-Uncensored` 16,10 GiB, `Uncensored-DealignAI-Q4_K_M` 22,31 GiB con DFlash2, `NVFP4-Abliterated` 43,24 GiB, tabla n-gram, LoRA de OpenUncensored) y para Muse sin censura con visión (17,98 GiB). Los packs `.basalt` de Hugging Face son formato 2 de Basalt 0.10 para Blackwell (`jesdga/Muse-Glimmer-1.5-Basalt`, `Shockem` y `da-z` de Qwen4), no cargables en lapilli-v100 (Basalt 0.7.3) — evidence: `https://huggingface.co/api/models?author=WaveCut`, `?search=basalt`, fichas de los modelos, checked 2026-12-21 20:30 UTC.
- Dos checkpoints de Qwen4 sin censura en local: producción sirve `-volta` (`Israeli-AI/Qwen4-35B-A3B-Uncensored-NVFP4-VOLTA`, Apache-2.0; `model-root` enlazado); `/srv/llm-models/qwen4-35b-a3b-uncensored-nvfp4` es `dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4` (11 de 11 shards iguales), licencia `dealignai-community-v0.3` que permite el uso interno y exige acuerdo para prestar servicio alojado a terceros — evidence: comparación de tamaños con la API de Hugging Face y `stat -c %i`, checked 2026-12-21 20:25 UTC.
- **22-dic 14:43 UTC**: el lanzador del barrido OC (`/srv/build-1cat/build-v2/oc-window-launch-20261222.sh`) no habría abierto nunca: la rama de procesos de su condición de «host en silencio» casaba con el `docker run` de producción, que lleva la imagen `onecat-v2-build` en su línea de mandatos. Corregido (exclusión por `--name onecat-v2-prod`, motivo de la espera registrado, tope comprobado durante la espera), probado en aislado en los tres casos, copia `.bak-20261222-pgrep`, relanzado a las 14:48:18 UTC; ventana abierta a las 14:56:23 UTC.
- **22-dic 17:02 UTC**: punto estable de las V100 fijado en 1402 MHz / 200 W (D13), aplicado en caliente con producción arriba: antes 1275/200 y después 1402/200 con HBM a 1053; exporter de LHU `lhu_v41_gpu_clk_mhz 1402`; humo de producción código 0; autoensayo del arnés 37 OK y 0 fallos. Hallazgo antiguo: el puente de arranque `/usr/local/sbin/gpu-power-limits.sh` no aplica nada porque `nvidia-smi -i N -L` da error de uso (código 2) en este driver.
- **22-dic 17:20 UTC**: verificación independiente (agente de sólo lectura) del cambio a 1402 MHz / 200 W: sin fallos en los siete puntos (estado en vivo, métricas de LHU, servicios y producción, diferencias contra las copias, ausencia de valores activos con 1275, HBM intacta, sintaxis). Riesgos anotados: el rango del arnés sigue admitiendo puntos desde 1275 a propósito; una futuro cambio de reloj debe propagarse a la vez a `nvidia-power-limit.service` y a LHU; hay copias `.bak` antiguas con 1275 junto a los ficheros activos.
- **22-dic 22:25 UTC**: la ventana TP1 en curso corre las patas de una en una (un motor en una GPU, la otra ociosa); el modo de pareja (`work/tp1_pair.sh`, `PAIR=1`) está probado en seco pero aún no con GPU. Flags por pata: volta-revival-35B con su perfil `qwen4-35b-a3b-tuned.json` y 11 variables `NINFER_*` con `--max-concurrency 1`; volta-revival-dense con el comando del README (`--max-concurrency 4`, KV int8, DFlash2 de 7); ninfer-all con KV int8, expertos en GPU, MTP de 6 o DFlash2 de 7, `--max-concurrency 1`, contexto 131k y `--default-reasoning-effort low`; lapilli con KV int8, `--max-running 4`, `--reasoning-budget-tokens 0`. Sin barrido de flags por motor hasta la fecha.
- **22-dic 22:48 UTC**: la variante CUDA de decode (puerto de #2010, #2012, #2006, #2011 y #2019 sobre la base de producción; rama `prod/2.3.0-api-fixes-w2fix-cuda` @ `d99e5d41cd`, runtime `/srv/llm-stack/onecat-v2-prodcuda-20261221`) ya está construida y medida: el informe del 21-dic la da equivalente a producción (flujo único 285,1 frente a 284,6 con dispersión de ±4,4 %; 6 flujos 524,5 frente a 520,2). Alfred la propuso portear el 22-dic sin conocer esa medida.
- **22-dic 23:12 UTC**: corrección de Joker a esta sesión: respondió un mensaje en inglés (error; el idioma de conversación es el español de España) y omitió el resumen de cierre interactivo de grill-me antes de ejecutar las decisiones D17, D18 y D20 (ejecutó directamente). Corregido: cierre pasado por el diálogo y confirmado por Joker antes de que la ventana abriera. La carga alta del host (22 a 27) la causa `qmd embed` (PID 2509037, proceso ajeno, unos 10 núcleos).

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-21 | ¿Cómo se usan las dos GPU a partir de ahora? | "De momento nos quedamos en la opcion 1 pero quiero que mandes hacer un deepresearch por cada enlace que te paso: https://github.com/simplexai-labs/PolyStrata https://github.com/RustingStudio/RustingStrata https://github.com/chris83-dev/lapilli-v100 https://github.com/iamwavecut/ninfer-all https://github.com/tuxKOH/ninfer-v100xN https://github.com/turboderp-org/exllamav3/pull/404 para ver la viabilidad de servir un modelo en cada gpu de manera eficiente como te he comentado, necesitamos estimaciones y datos" | Mantener Qwen4 en TP2. Provisional: se reabre si los seis research (uno por enlace, briefing en `/srv/llm-stack/2026-12-21-briefing-un-modelo-por-gpu.md`) cambian el panorama |
| Cierre | 2026-12-21 ~22:45 UTC | Resumen de cierre del plan TP1 (v4), con la tabla C1 a C8 y el orden de ejecución | "Confirmar y ejecutar (Recommended)" | Plan confirmado tal cual: empezar por volta-revival y ninfer-all; dos ventanas por la puerta de tráfico; producción no se conmuta; relojes y potencia sin tocar. Ejecución en `/srv/repos/1Cat-vLLM/odd/tasks/tp1-un-modelo-por-gpu.md` |
| D1b | 2026-12-21 | ¿Cerramos la vía de un modelo en cada GPU, la medimos antes de cerrarla, o la adoptamos? (reapertura de D1 con los seis informes) | "Tp2 por ahora en producción y hay que trazar un plan para ver la mejor combinación en TP1 entre lapilli-v100 , ninfer-all y 1catRT, marcame la viabilidad en una tabla con las posibles conbinaciones y las métricas estimadas de todo, velocidad, contexto maximo, etc etc etc" | Sustituye a D1 en lo provisional: TP2 se queda; se traza un plan de validación con tabla de combinaciones (`/srv/llm-stack/2026-12-21-plan-tp1-un-modelo-por-gpu.md`). La ejecución del plan espera la confirmación de cierre |
| Cierre OC + undervolt | 2026-12-22 ~16:30 UTC | Resumen de cierre del plan de benchmarking OC + undervolt | "Confirmar y ejecutar (Recommended)" | Fase A hoy; ventana del barrido por la puerta de tráfico; fase C con el punto elegido; undervolt se decide después; ventanas TP1 después de estabilizar |
| D9 | 2026-12-22 | ¿Abro en el repositorio de FBR la petición de tope o desplazamiento del voltaje del núcleo? | "esto hazlo please: Pedírselo a FBR, los autores de v100-unlock: ellos ya tienen el camino de la BAR0. Se lo puedo plantear como petición en su repositorio, con la advertencia de que el voltaje no es un registro sino el PMU. Es una acción hacia fuera: lo hago si me lo ordenas." | Hecho: issue #4 de `FBR-ROM/FBR-RAM-Downloader` (https://github.com/FBR-ROM/FBR-RAM-Downloader/issues/4), abierto a las 12:41 UTC como `SabaTech-dev`, con divulgación de asistencia de IA; sin duplicados previos; texto íntegro en `reports/research/2026-12-22-fbr-v100-unlock-peticion-voltaje.md` |
| D6 | 2026-12-22 | ¿Con qué criterio se elige el punto estable de reloj y potencia al cerrar el barrido? | "la opción 1 pero con techo de 78" | Rendimiento con techo térmico de 78 °C (GPU y HBM) en el tramo de carga sostenida y sin deratings de LHU |
| D7 | 2026-12-22 | ¿Qué hacemos con la fase de undervolt con nvdriver? | "Decidir tras el barrido (Recommended)" | Se decide con la tabla del barrido OC en la mano; sin riesgo de kernel hasta saber si aporta |
| D8 | 2026-12-22 | ¿Cómo se aplica cada punto del barrido con LHU gestionando las GPU? | "Que lo gestione LHU (Recommended)" | Parametrizar el reloj de núcleo en LHU por entorno y aplicar cada punto con un override; la guarda térmica sigue activa |
| D3 | 2026-12-21 | ¿Invertimos ahora en llevar el carril Mini-PD a main para Qwen4 en TP2 por PCIe? | "la opcion 1 , pero dime una cosa, esto solo pasa con el modelo qwen4 o pasa con mas modelos?" | No ahora. Pregunta del dueño respondida con `lane.rs` (véase el registro de la sesión) |

- Plan de validación en `/srv/llm-stack/2026-12-21-plan-tp1-un-modelo-por-gpu.md` (tabla de combinaciones C1 a C7, fases 0 a 2, criterios de aceptación propuestos y coste).

- Cierre (primera petición de confirmación, 21-dic ~20:15 UTC), respuesta literal del dueño: «Antes de confirmar quiero que veas lo siguiente para ver si con los modelos que ya tenemos y estas urls sacamos algo mas en claro: https://huggingface.co/WaveCut/models https://huggingface.co/models?sort=downloads&search=basalt». Atendida: hechos del 20:30 UTC y sección 5 del plan; se vuelve a pedir la confirmación con el plan actualizado.

- lapilli-v100 tiene catálogo de packs medidos con revisión fija, SHA-256 y comando de descarga (README «Recommended models»; página About, Models y API `POST /api/models/install`). Para Qwen4-35B-A3B en una V100: `jesdga/Qwen4-35B-A3B-Basalt` revisión `48ac2749`, `Qwen4-35B-A3B-NVFP4.basalt` de 45,4 GB (147 y 186 tok/s). Sin variantes sin censura ni Muse. Nuestro pack local de 46,2 GB no es ese. Los packs sin censura de terceros (`da-z` 32,0 GiB, `Shockem` 41,8 GiB, `sandpies` 43,0 GiB) usan filas int8 y FP8 que esta versión de lapilli no lee — evidence: `gh api repos/chris83-dev/lapilli-v100/contents/README.md` (líneas 175-232) y `docs/configuration/models.md` (líneas 116-168); fichas de Hugging Face; `ls -la /srv/llm-models/lapilli-v100`, checked 2026-12-21 21:00 UTC (pregunta del dueño en el segundo cierre).

- Cierre (segunda petición de confirmación, 21-dic ~21:00 UTC), respuesta literal del dueño: «Me parece bien, pero he encontrado 2 repositorios que nos podrían encajar y quiero que uses repomix --remote en ellos para que indagues: https://github.com/ddominet/volta-revival-35B y https://github.com/ddominet/volta-revival-dense». Packs generados en `/srv/llm-models/ninfer-coder390/research/repomix/volta-revival-{35b,dense}-main-remote-20261221.md`; research en curso. `ddominet/volta-revival-35B` anuncia Qwen4-35B-A3B en una V100 de 32 GB con 524k de contexto, unos 7.000 tok/s de prefill y «200+ tok/s» de decode (C++, Apache-2.0, creado el 12-dic, último envío 18-dic); `ddominet/volta-revival-dense` anuncia Muse-Glimmer 1.5 30B con imágenes y 1M de contexto en una V100, con unos 1.700 tok/s de prefill (último envío 21-dic). Antecedente: `nbald/volta-forever`, nulo para nosotros desde el 5-dic por la issue #39 sin respuesta — evidence: `gh repo view`, `gh api repos/.../commits`, checked 2026-12-21 21:20 UTC.

- volta-revival: dos motores C++/CUDA de linaje NInfer, Apache-2.0, sin relación con `nbald/volta-forever` más allá del nombre. Medido por el autor en una V100-PCIe con ECC desactivado, memoria a 1.107 MHz y 250 W: Qwen4-35B-A3B NVFP4 a 203,5 tok/s de media (618 reescribiendo archivo), prefill de 7.233 tok/s, 1.048.576 tokens por sesión, 412-440 tok/s con ocho sesiones; Muse-Glimmer a 163,9 tok/s con 2k de contexto, 94,1 con 30k y 61,7 con 1M, prefill de 1.700 tok/s hasta 1M. Nuestras tarjetas: 877 MHz y 200 W de fábrica, ECC desactivado, por lo que se estima un 15-25 % menos. Qwen4 exige conversión por la ruta GGUF (compatibilidad con los tensores PLE sin probar); Muse solo lee el artefacto NInfer-all de WaveCut. Compilación de unas 2 horas, 155 GB de disco, ventana de 90-120 min — evidence: packs repomix `volta-revival-{35b,dense}-main-remote-20261221.md` (README de cada uno), informe del research, `nvidia-smi --query-gpu=ecc.mode.current,clocks.max.memory,power.limit`, checked 2026-12-21 22:30 UTC.

- Pregunta del dueño (21-dic, tras confirmar el plan): «podemos ver lo del driver que utiliza para hacer ese overlock+ undervolt sin tocar la velocidad de la VRAM que ya está perfecta». Hechos verificados: (1) el autor de volta-revival no documenta ningún «undervolt» ni comandos: su tarjeta de referencia es una V100-PCIe de 32 GB con límite de 250 W (el de fábrica de esa tarjeta), ECC desactivado, memoria a 1.053 MHz (35B) o 1.107 MHz (dense) y SM a 1.530 MHz (dense); su propia guía dice de no cambiar ECC, relojes ni potencia sin el operador. (2) Nuestras SXM2: ECC desactivado; **memoria a 1.053 MHz** (la de aplicaciones es 877): el dueño tiene razón, ya está al nivel de la tarjeta de referencia del repositorio de Qwen4; SM bloqueado a 1.275 MHz (máximo 1.530) y límite de 200 W (el de fábrica de la tarjeta es 300 W, máximo 300 W), fijados por `nvidia-power-limit.service` (decisión del 1-dic; en noviembre probó 1402 MHz con 220 W); 0 Xid en 30 días. (3) Ninguna unidad ni guion fija la memoria a 1.053 MHz: tras un reinicio volvería a 877 MHz. (4) El driver 580.196.07 admite `-lmc` y `-lgc` — evidence: `nvidia-smi -i 0 -q -d POWER,CLOCK`, `nvidia-smi --help`, `/etc/systemd/system/nvidia-power-limit.service`, packs repomix de volta-revival, `journalctl -k --since -30d`, checked 2026-12-21 23:55 UTC. Corrección: la estimación de «15-25 % menos que el autor» era demasiado pesimista para el decode (limitado por memoria, ya igualado); queda la diferencia de reloj de SM (1.275 frente a 1.530) y de potencia (200 frente a 250 W), que afecta sobre todo a prefill, atención con contexto largo y la verificación del borrador.

- Orden de Joker (22-dic, literal): «Hazle repomix --remote al repositorio de nvdriver y si es necesario skill-seekers, analizalo bien a fondo y si hace falta manda un deeppresearch de casos en la comunidad y en foroes especialziados que la estén usando, no subas bajo ningún concepto la velocidad de HBM, nosotros la queremos a 1053 porque no da errores nunca hasta la fecha y lo hacemos gracias a una librería que nos bajamos hace un tiempo para que quedase fija a esa velocidad, pero si que nos vendría bien el tema de poder tocar lo del voltaje para mantener la temperatura a ralla sin perder potencia de computo.» Restricción dura anotada: HBM a 1053 MHz, no se sube. Hechos: `nvdriver/nvdriver` (Rust, MIT, 27-nov-2026, 9.916 estrellas) sustituye a `nvidia.ko`; en jokerserver corre el propietario 580.196.07; la memoria está a 1053 MHz sin que ninguna unidad lo fije en el arranque y sin que el historial de shell revele el comando; con nvdriver el valor por defecto es 877,5 MHz y hay que fijar 1053 de forma explícita — evidence: `lsmod`, `/proc/driver/nvidia/version`, `nvidia-smi -q -d CLOCK`, README de nvdriver, checked 2026-12-22.

- Análisis de nvdriver (22-dic; informe `reports/research/2026-12-22-nvdriver-analisis.md`; comprobado por el orquestador en el clon `b2e8705`): (1) HBM: `MHz = 13,5 × v100_hbm_ndiv`; `v100_hbm_ndiv=78` da exactamente 1053 MHz (0 = 877,5; 80 = 1080; 82 = 1107); se fija en `/etc/modprobe.d/nvdriver.conf` (o `v100_hbm_ndiv_map` por BDF) y hay que desactivar el calibrador automático `nvdriver-tune`, que recorre 82 → 78 → 74 → 70 → 67 → 65; no existe bloqueo absoluto: el backoff adaptativo puede bajar de 78 ante errores, nunca subir. (2) Voltaje: `v100_pmu_volt` (defecto 1), `v100_p0_volt_uv` (microvoltios, 0 = automático; ventana de 650.000 a 1.050.000, paso 6.250) y `v100_pmu_power`; no hay offset ni tabla V/F editable: usa la curva del VBIOS (750 mV a 1290 MHz, 837,5 mV a 1425, 900 mV a 1530). `nvidia-smi -pl` acciona un gobernador de 5 Hz que ajusta voltaje y reloj juntos; guarda térmica que baja a 1350 MHz a 75 °C y a 1200 a 81 °C. Medido por el proyecto: 1530 MHz a 837,5 mV y 245-249 W; con `-pl 185`, 768 mV, 1327 MHz y 175,6 W manteniendo 108,4 TFLOPS FP16 (el propietario da 97,69). (3) Riesgos: `HANDOFF.md` registra pánicos de anfitrión por `GHES: Fatal hardware error` durante `VOLT_SET_VOLTAGE` el 9-dic (caída a 0,300 V por `voltMaxLimituV=0`), **también en pruebas con VFIO** (los pánicos 4 y 5, ~13 s después de `vfio-pci reset done`), luego corregidos con compuertas y seguidos de pruebas VFIO sin pánico; un reinicio colgado ~50 min tras un reset PCI en noviembre; proyecto de 25 días; 186 issues abiertas (sin contar PR). (4) Bloqueo local: `tools/extract_gv100_firmware.py` exige el `nv-kernel.o_binary` de 580.178.04 con SHA-256 fijo y jokerserver lleva 580.196.07. (5) Instalación: `AUTOLOAD=0` carga `nvidia_rs` solo en el arranque actual; `AUTOLOAD=1` instala blacklist, `install nvidia /bin/false` y `/etc/modules-load.d`, con `update-initramfs -u` y reinicio; vuelta con `./uninstall.sh` más initramfs y reinicio; Docker/CDI necesita parches y el P2P por PCIe entre dos V100 SXM2 no está medido — evidence: `grep` en `README.md`, `docs/v100-notes.md`, `src/nvidia/kernel/pmu_bringup.rs`, `HANDOFF.md` (secciones 0-Z y 0-Y), `tools/extract_gv100_firmware.py`, `gh issue list`, checked 2026-12-22.

- La librería que fija HBM a 1053 MHz es `v100-unlock`, de `FBR-ROM/FBR-RAM-Downloader` (agente estático en Rust; instalado en `/usr/local/sbin/v100-unlock`, root, 28-nov-2026; clon del equipo en `/srv/repos/fbr-ram-downloader`). Comandos `status` (solo lectura), `apply` (1053 MHz), `apply --sprint` (1080), `apply --ndiv N` (27 MHz × N / 2, hasta 1107) y `restore`. Solo actúa sobre el reloj de HBM, no sobre voltajes; el cambio es volátil: tras un reinicio vuelve a 877 MHz y la unidad de systemd del ejemplo de su README no está instalada; su README recomienda desactivar ECC para evitar retirada de páginas con un reloj malo — evidence: `v100-unlock --help`, README del repositorio, `/home/joker/scripts/vram_watch_fbr.sh`, checked 2026-12-22.
- Research de comunidad y foros sobre nvdriver (22-dic; informe `reports/research/2026-12-22-nvdriver-comunidad-y-foros.md`; comprobado por el orquestador): 434 issues en 25 días, 186 abiertas, 156 sobre V100; siguen abiertos un congelamiento duro del anfitrión en una V100-PCIe (#457, 3-dic), un cuelgue de todo el sistema con llama.cpp y fallo de arranque en una V100 SXM2 (#627, 5-dic), un informe de campo con «lotería de Xid 31» y cuelgues silenciosos en una DGX V100 (#1995, 19-dic) y **copias P2P por BAR1 que devuelven datos del peer equivocado en 8× V100-SXM2-32GB (#2039, 19-dic)**; el instalador subía la HBM a 1107 MHz aun con `v100_hbm_ndiv=0` (#1812, abierta). A igualdad de HBM, la inferencia va a 0,886-0,912 del propietario en prefill y decode (#367, vLLM con 4× V100). El texto del autor de volta-revival está en Reddit r/v100 (`u/ddominico`, https://www.reddit.com/r/v100/comments/1yq2f2d/`), sin réplicas de terceros; es la única serie de offsets con estabilidad verificada. Con el controlador propietario no existe control de voltaje en Linux (NVIDIA no lo expone; `gpu-unlock` no aplica a V100 según su autor). Recomendación: no instalar nvdriver en el host compartido — evidence: `gh issue view 457|627|1995|2039|1624|1812`, `gh issue list`, checked 2026-12-22.

- Respuesta de Joker (22-dic, literal) a la conclusión sobre nvdriver: «Haz pruebas antes de continuar con producción actual, teniendo en cuenta velocidad del nucleo de las gpus, potencia, carga, temperaturas y el resto de valores que sean necesarios medir, ten en cuenta nuestro servicio LHU y tracemos un plan de benchmarking de OC + Undervolt antes de continuar y ya luego de que dejemos eso establecido pasamos a hacer las pruebas de los motores para TP1. Añade a al skill de revision de repositorios upstream el repositorio de volta-revival, nvdriver, y los repositorios de motores de inferencia que nos interesan y que aún no están.» Efecto: la secuencia pasa a ser plan de benchmarking OC + undervolt primero (borrador en `/srv/llm-stack/2026-12-22-plan-benchmark-oc-undervolt.md`), estabilizar el ajuste de GPU, y después las ventanas de motores en TP1. Skill `upstream-sweep` actualizada el 22-dic con volta-revival-35B y -dense, PolyStrata, Basalt, exllamav3, nvdriver, FBR (`v100-unlock`) y las fuentes de Hugging Face WaveCut, jesdga e Israeli-AI.
- Hechos de LHU verificados (22-dic): `lhu-optimizer.service` (LHU v4.1, `/srv/benchmarks/lhu/lhu_optimizer_v41.py`, sondeo cada 2 s) vuelve a fijar el reloj de núcleo (`-lgc 1275`, fijo en el código), la potencia (`LHU_PL_GPU0`, `LHU_PL_GPU1`, por entorno) y la HBM con `v100-unlock` (`LHU_HBM_MHZ=1053`), y aplica un override térmico (GPU > 80 °C o HBM > 80 °C → baja la potencia). En la ventana de Muse del 20-dic hizo 43 cambios de potencia; en la del 21-dic, ninguno; cero Xid. `INFRA.md` describe cuatro capas alineadas a 200 W y 1275 MHz. Regla LHU: el host no se reinicia nunca por un agente — evidence: `grep` en `lhu_optimizer_v41.py`, `journalctl -u lhu-optimizer.service`, `INFRA.md`, checked 2026-12-22.

- Fase A del barrido OC verificada (22-dic 13:50 UTC): evaluación automática de riesgo no disponible (el arnés `/srv/build-1cat/serve-qwen4-35b-tp2/ab` no es un repositorio git; no se infiere el nivel); elemento de alto riesgo 5 (el cambio gobierna `lhu-optimizer.service`); verificador independiente: B1 y B2 corregidos tras una tanda de corrección y una re comprobación, B3 desestimado con evidencia (cadenas de consola en español por convención del arnés). El dueño fijó el techo térmico en 78 °C y se lee como «78,0 pasa, 78,1 no» (supuesto anotado). Lanzador de la ventana en marcha desde las 13:53 UTC.
| D10 | 2026-12-22 ~14:50 UTC | ¿Qué hacemos con la compilación de ninfer-all en curso (tag 2026-12-21.6, 59 commits por detrás), sabiendo que el lanzador del barrido OC espera a que el host esté en silencio? | "Parar, compilar tras la OC (Recommended)" | Detenida a las 14:43:42 UTC en 188/521 (contenedor `sharp_ishizaka`; `build.log` anotado; sin binarios). La recompilación quedó después sustituida por D12: primero el paquete oficial, y sólo se compila si no arranca |
| D11 | 2026-12-22 ~14:50 UTC (textos aprobados a las ~14:58 UTC) | ¿Hacemos algo hoy en nuestras issues de 1CatRT sin respuesta (#1937, #1938, #1899)? Y después: ¿publico los dos textos tal cual? | "Seguimiento y cerrar #1937 (Recommended)" · "Publicar tal cual (Recommended)" | Hecho a las 15:00 UTC como `SabaTech-dev`, con divulgación de asistencia de IA: comentario de cierre en #1937 (https://github.com/1CatAI/1CatRT/issues/1937#issuecomment-7955793047) y cierre como resuelta por #1950; seguimiento en #1938 (https://github.com/1CatAI/1CatRT/issues/1938#issuecomment-7955794725), que sigue abierta. #1899 sin tocar |
| D12 | 2026-12-22 ~14:55 UTC | ¿Cómo obtenemos ninfer-all 2026-12-22.5 después de la ventana OC, sabiendo que la release publica un binario Linux con sm70 y que el plan decía compilar? Joker había señalado la release antes de decidir: «además ninfer-all ha sacado nueva version https://github.com/iamwavecut/ninfer-all/releases/tag/2026-12-22.5» | "Opción 1 y siempre tiramos de paquete oficial primero para ahorrar tiempo en compilaciones" | Regla general: antes de compilar cualquier motor, probar primero su paquete oficial. Para ninfer-all: tras la ventana OC, descargar el paquete Linux CUDA 12.9 con sm70 de la release, verificar SHA-256 contra su manifiesto y comprobar que arranca sin GPU; compilar desde el tag sólo si no arranca |
| D13 | 2026-12-22 ~16:40 UTC | ¿Qué punto fijo como estado permanente de reloj y potencia de las V100 tras el barrido OC? | "Fijar 1402 MHz / 200 W (Recommended)" | Criterio D6: único punto que cumple el techo de 78 °C con margen en el pico (75 °C) y cero deratings. Medido: 339,9 tok/s a 1 flujo (+7,8 %) y 544,2 a 6 (+6,0 %), prefill +5,4 %, TTFT de 24k de 5,90 a 5,60 s, 207/249, mismas 40 respuestas en las 7 patas; +8 % de energía por token. Aplicado a las 17:02 UTC en LHU, `nvidia-power-limit.service`, `persist.env`, dashboard y arnés (copias `.bak-core1402-200w-20261222`); documentado en `INFRA.md` y en las skills `1cat-v2` y `lapilli-v100`. Marcha atrás: restaurar esas copias y reiniciar `lhu-optimizer.service` |
| D14 | 2026-12-22 ~17:30 UTC | ¿Cómo incorporo el razonamiento al banco de 249, sabiendo que producción razona por defecto en low y que el banco apaga el razonamiento? Joker (literal): «Importante que el banco de 249 lo hagas mejor con pensamiento activo en low que lo traen siempre todos los modelos no?» | "Dos bancos por pata (Recommended)" | Hechos: `serve-prod.sh` no pasa opciones de razonamiento; prueba en vivo con `thinking_budget.py`: 58 y 171 tokens de razonamiento sin indicar nada y 0 con presupuesto 0; `benchlib2.py` envía `enable_thinking: false` y reserva 24 tokens. Dos pases por pata: el actual (sin pensamiento, comparable con el histórico) y otro con razonamiento en low explícito, juzgando sólo la respuesta final; sin editar `benchlib2.py` ni `eval_quality.py`. Tarea T14 |
| D15 | 2026-12-22 ~17:50 UTC | ¿Qué hago con el puente de arranque `gpu-power-limits.sh`, que nunca aplicaba sus límites? | "Arreglar la comprobación (Recommended)" | Causa: `nvidia-smi -i N -L` da error de uso (código 2) en este driver. Cambiada por `nvidia-smi -i N --query-gpu=name --format=csv,noheader` en `/usr/local/sbin/gpu-power-limits.sh` (copia `.bak-core1402-200w-20261222`); servicio rearrancado a las 17:54:06 UTC: «GPU0: power limit 200W OK», «GPU0: clock lock 1402MHz OK», igual en GPU1; tope de CPU intacto. La copia antigua de `scripts/gpu-split-test/` (21-ago, sin bloqueo de reloj) no se toca |
| D16 | 2026-12-22 ~22:25 UTC | ¿En qué orden se hace el ajuste de flags y variables de entorno por motor respecto a la comparación TP1? Joker (literal): «estás haciendo las pruebas a la vez de 2 en 2? es decir montando una gpu un motor y un modelo y otra gpu con otro motor y otro modelo? Importante con las mejores flags y variables de entorno para cada motor y modelo?» | "Ajustar antes de comparar (Recommended)" | Hechos: las patas TP1 llevaban las flags que publica cada autor para V100 sin ajustar para el caso de uso (45k de contexto, 1 a 3 flujos); todos los motores de Qwen4 arrancaban con concurrencia 1. Se añade una fase de ajuste (2 o 3 variantes por motor, ventana corta) antes de la comparación final; la pareja (una GPU con un motor y un modelo, la otra con otro) se prueba con la mejor configuración de cada motor. La ventana aligerada en curso queda como base por defecto |
| D17 | 2026-12-22 ~22:50 UTC | ¿Cómo organizo las ventanas de esta noche, con la puerta cerrada por carga del host? | "Una ventana: base y ajuste (Recommended)" | Hechos: umbral de carga de la puerta fijo en `run-opciones-window.sh:36` (modo `check`) y configurable en el modo `wait` (`LOAD_MAX` en `work/gate-libershift.sh`); carga entre 6,1 y 7,5 desde las 22:16 UTC con la CPU al 86 % libre y cero peticiones de clientes. Hecho: umbral también configurable en `check` (`LOAD_MAX`, defecto 6); una sola ventana con 14 patas (3 base y 11 variantes) lanzada a las 23:02 UTC con `LOAD_MAX=9`; la condición de clientes (3 o menos peticiones en 10 min) no cambia. Supuesta limitación: el comentario del arnés avisa de que la comunicación TP2 por PCIe de producción es sensible a la CPU del host, así que las cifras TP1 de esta noche no son estrictamente comparables con las de producción |
| D18 | 2026-12-22 ~22:50 UTC | ¿Qué hago con la medición de volta-revival-35B a 3 flujos, si declara 64 GB de RAM y el host tiene 61 GiB? | "Probar 2 sesiones con límite (Recommended)" | La variante `tp1-volta-qwen4-tune-two` va al final de la ventana con el contenedor limitado a 30 GiB y un vigía que mata el contenedor si la RAM disponible del host baja de 6 GiB; la de 4 sesiones sigue pendiente por RAM |
| D20 | 2026-12-22 ~22:50 UTC | ¿Cuándo hago la prueba de pareja (una GPU con un motor y un modelo, la otra con otro)? | "Segunda ventana corta (Recommended)" | Después de la ventana de ajuste: se eligen la mejor variante de Qwen4 y la de Muse según la tabla medida y se abre una ventana de 15 a 20 minutos con las dos patas a la vez y los turnos de agente sobre 45k |
| Cierre ronda T15 | 2026-12-22 23:15 UTC | Resumen de cierre de la ronda (grill-me): decisiones D17, D18 y D20; supuestos D19, sonda común para base y variantes sin el banco clásico de 6 flujos, y cifras no estrictamente comparables con producción por el umbral relajado; orden: ventana única de 14 patas, informe de ajuste, elección de la mejor variante por modelo y ventana corta de pareja; fuera de ámbito: undervolt, cambiar producción, la variante de 4 sesiones y portear los cinco PR de Alfred | "Confirmar y ejecutar (Recommended)" | Ejecución tal cual. El lanzador sigue en espera: un proceso ajeno (`qmd embed`, indexación del wiki de QMD) consume unos 10 núcleos y mantiene la carga del host en 22 a 27, por encima del umbral de 9; no se toca |
| D21 | 2026-12-23 00:11 UTC | La ventana base + ajuste llevaba 69 min sin abrir por la carga del host. Joker (literal): «abre ya» | "abre ya" | Orden expresa de forzar la puerta: lanzador con `GATE` parametrizable (defecto `wait`; copia `.bak-20261223-gate`) y relanzado con `GATE=force` a las 00:11:25 UTC («AVISO: apertura forzada por GATE=force»); 14 patas en orden priorizado, fin de ventana 02:26 UTC. En el último check no había peticiones de clientes (0 POST en 10 min), así que el forzado no cortó a nadie; la carga del host estaba en 9,5 al abrir |
| D22 | 2026-12-23 02:55 UTC | Decisión final del plan TP1 y pasos siguientes. Joker (literal): «Vamos a mantener de momento TP2 en :8009 y sutituye el sistema de fallback a nuetra mejor convinación de TP1, haz una prueba antes de darlo por bueno. Despues haz un barrido con upstream-sweep Luego usa tu skill cleanup-audit para guardar todo lo que nos sirve de todas las pruebas realizadas y hacer limpieza, que entiendo que hay muchas cosas que nos sobran ya.» | Ejecución autorizada: (1) :8009 permanece en TP2 «fix W2»; (2) el fallback (hoy 1Cat V1, `onecat-vllm-prod.service.v1` y `switch-engine.sh --to v1`) pasa a ser la mejor combinación TP1 (lapilli v0.16 con el pack oficial Qwen4 y `--ple-io ram` en una GPU, y volta-revival-dense con Muse-Glimmer en la otra), previa prueba sin darlo por bueno y sin tocar la unidad activa de :8009; (3) barrido `upstream-sweep` desde el corte del 22-dic; (4) `cleanup-audit` con rescate previo y propuesta por olas |

| D23 | 2026-12-23 12:05 UTC | Composición del sistema de fallback. Joker (literal): «Importante que el sistema de fallback ponga el que lleve el qwen4 sin censura en el puerto 8009 y con el mismo alias que ya tiene produccion y el que lleva el muse glimmer 1.5 sin censura le ponga el alias del modelo y en el puerto 8008 si está libre si no en el 8007 y luego ambos en el litlellm y con la misma apikey que este ya tiene.» | Ejecución autorizada: (1) Qwen4 sin censura (lapilli + pack `qwen4-35b-a3b-uncensored-volta.basalt`) en :8009 con alias y clave de producción; (2) Muse-Glimmer 1.5 sin censura con alias de modelo (`muse-glimmer-1.5-30b-uncensored`, supuesto) en 8008 si está libre y si no en 8007 (8008 ocupado por `matrix-synapse` → 8007); (3) ambos en LiteLLM con la clave que ya usa (idéntica a la de producción) |

|
 
D
2
4
 
|
 
2
0
2
6
-
1
2
-
2
3
 
1
3
:
0
5
 
U
T
C
 
|
 
O
l
a
 
3
 
d
e
 
l
a
 
l
i
m
p
i
e
z
a
.
 
J
o
k
e
r
 
(
l
i
t
e
r
a
l
)
:
 
«
E
l
 
1
,
 
e
l
 
3
 
y
 
e
l
 
4
 
p
e
r
o
 
r
e
v
i
s
a
 
q
u
e
 
n
o
 
l
o
s
 
n
e
c
e
s
i
t
e
m
o
s
.
»
 
|
 
C
o
m
p
r
o
b
a
d
o
 
q
u
e
 
e
r
a
n
 
l
a
 
m
a
r
c
h
a
 
a
t
r
á
s
 
d
e
 
n
i
n
f
e
r
 
(
u
n
i
d
a
d
e
s
 
d
e
s
h
a
b
i
l
i
t
a
d
a
s
,
 
n
a
d
a
 
a
c
t
i
v
o
 
l
a
s
 
u
s
a
)
 
y
 
e
j
e
c
u
t
a
d
o
 
1
3
:
1
5
 
U
T
C
:
 
i
m
a
g
e
n
 
`
n
i
n
f
e
r
-
v
1
0
0
:
0
.
3
.
1
-
r
e
u
s
e
-
t
r
a
c
e
`
,
 
c
a
c
h
é
 
d
e
 
D
o
c
k
e
r
,
 
`
h
u
i
h
u
i
-
a
b
l
i
t
e
r
a
t
e
d
-
n
v
f
p
4
`
 
y
 
`
q
w
e
n
4
-
3
5
b
-
a
3
b
`
;
 
`
/
s
r
v
`
 
5
8
2
 
→
 
6
6
6
 
G
 
l
i
b
r
e
s
.
 
`
/
t
m
p
/
o
p
e
n
c
o
d
e
`
 
a
j
e
n
o
 
c
o
n
s
e
r
v
a
d
o
 
|


|
 
D
2
5
 
|
 
2
0
2
6
-
1
2
-
2
3
 
1
3
:
0
5
 
U
T
C
 
|
 
M
a
t
r
i
x
 
e
n
 
j
o
k
e
r
s
e
r
v
e
r
.
 
J
o
k
e
r
 
(
l
i
t
e
r
a
l
)
:
 
«
M
a
n
d
a
 
u
n
 
s
u
b
a
g
e
n
t
e
 
b
u
s
c
a
r
 
e
n
 
v
n
i
c
-
a
l
f
r
e
d
 
o
 
m
a
n
d
a
l
e
 
u
n
 
A
2
A
 
a
 
A
l
f
r
e
d
 
p
r
e
g
u
n
t
a
n
d
o
l
e
.
»
 
|
 
C
o
n
s
u
l
t
a
d
o
 
v
n
i
c
-
a
l
f
r
e
d
 
p
o
r
 
e
l
 
r
e
l
e
 
`
a
i
c
`
 
(
s
ó
l
o
 
l
e
c
t
u
r
a
)
:
 
a
l
l
í
 
h
a
y
 
o
t
r
a
 
i
n
s
t
a
n
c
i
a
 
(
«
m
a
r
-
i
a
»
,
 
`
s
e
r
v
e
r
_
n
a
m
e
:
 
s
a
b
a
t
e
c
h
.
d
e
v
`
)
,
 
n
o
 
u
n
a
 
m
i
g
r
a
c
i
ó
n
.
 
E
n
 
j
o
k
e
r
s
e
r
v
e
r
 
`
m
a
t
r
i
x
-
s
y
n
a
p
s
e
`
 
s
i
g
u
e
 
v
i
v
o
 
y
 
l
o
 
u
s
a
 
e
l
 
g
a
t
e
w
a
y
 
d
e
 
O
p
e
n
C
l
a
w
;
 
s
e
 
d
e
j
a
 
i
n
t
a
c
t
o
,
 
M
u
s
e
 
d
e
l
 
f
a
l
l
b
a
c
k
 
e
n
 
:
8
0
0
7
.
 
D
e
c
i
s
i
ó
n
 
d
e
 
r
e
t
i
r
a
d
a
 
o
 
m
i
g
r
a
c
i
ó
n
 
p
e
n
d
i
e
n
t
e
 
d
e
 
J
o
k
e
r
 
|


|
 
D
2
6
 
|
 
2
0
2
6
-
1
2
-
2
3
 
1
3
:
0
5
 
U
T
C
 
|
 
P
u
b
l
i
c
a
c
i
ó
n
 
d
e
 
`
n
i
n
f
e
r
-
c
o
d
e
r
3
9
0
`
.
 
J
o
k
e
r
:
 
«
N
o
 
p
u
b
l
i
c
a
r
 
(
R
e
c
o
m
e
n
d
a
d
o
)
»
 
|
 
E
l
 
c
o
m
m
i
t
 
`
d
d
4
1
f
3
b
`
 
d
e
l
 
b
a
r
r
i
d
o
 
q
u
e
d
a
 
e
n
 
l
o
c
a
l
 
|


|
 
D
2
7
 
|
 
2
0
2
6
-
1
2
-
2
3
 
1
2
:
4
0
 
U
T
C
 
|
 
V
e
n
t
a
n
a
s
 
d
e
 
l
a
 
c
a
m
p
a
ñ
a
 
d
e
l
 
m
o
t
o
r
.
 
J
o
k
e
r
 
(
l
i
t
e
r
a
l
)
:
 
«
A
b
r
i
m
o
s
 
v
e
n
t
a
n
a
 
e
n
t
o
n
c
e
s
 
p
a
r
a
 
p
r
o
b
a
r
 
t
o
d
a
s
 
l
a
s
 
m
e
j
o
r
a
s
 
p
a
r
a
 
n
u
e
s
t
r
o
 
m
o
t
o
r
 
d
e
 
p
r
o
d
u
c
c
i
ó
n
 
t
a
n
t
o
 
p
a
r
a
 
q
w
e
n
 
4
 
c
o
m
o
 
p
a
r
a
 
m
u
s
e
»
 
y
 
«
L
u
e
g
o
 
h
t
t
p
s
:
/
/
g
i
t
h
u
b
.
c
o
m
/
d
d
o
m
i
n
e
t
/
v
o
l
t
a
-
r
e
v
i
v
a
l
-
d
e
n
s
e
/
r
e
l
e
a
s
e
s
/
d
o
w
n
l
o
a
d
/
v
5
.
1
.
0
/
M
u
s
e
-
G
l
i
m
m
e
r
-
1
.
5
-
3
0
B
-
U
n
c
e
n
s
o
r
e
d
-
N
V
F
P
4
-
n
i
n
f
e
r
a
l
l
-
v
4
.
r
i
d
g
e
 
p
a
r
a
 
p
r
o
b
a
r
 
m
u
s
e
 
e
n
 
t
p
1
»
 
|
 
D
o
c
u
m
e
n
t
o
 
d
e
 
f
e
a
t
u
r
e
 
`
o
d
d
/
t
a
s
k
s
/
m
o
t
o
r
-
p
r
o
d
u
c
c
i
o
n
-
m
a
i
n
-
1
2
2
3
.
m
d
`
 
(
S
1
,
 
S
2
)
.
 
T
r
e
s
 
v
e
n
t
a
n
a
s
 
p
o
r
 
l
a
 
p
u
e
r
t
a
 
d
e
 
t
r
á
f
i
c
o
:
 
A
 
Q
w
e
n
4
 
(
p
r
o
d
u
c
c
i
ó
n
 
f
r
e
n
t
e
 
a
 
`
m
a
i
n
@
e
8
3
a
c
7
1
5
a
b
`
)
,
 
B
 
M
u
s
e
 
T
P
2
 
c
o
n
 
v
i
s
i
ó
n
 
e
n
 
`
m
a
i
n
`
,
 
C
 
M
u
s
e
 
T
P
1
 
c
o
n
 
v
o
l
t
a
-
r
e
v
i
v
a
l
-
d
e
n
s
e
 
v
5
.
1
.
0
 
(
s
i
n
 
y
 
c
o
n
 
r
i
d
g
e
)
 
|


## Assumed defaults

Reversibles e internos; se vuelven a listar en el cierre.

- Conservar los artefactos de hoy (rama de la variante, runtime `onecat-v2-prodcuda-20261221`, builds `out-prodcuda` y `out-maintip`, pack de Muse con visión): ocupan poco disco relativo (87 MB propios más 865 MB y 23,5 GB) y son los que permiten repetir ventanas sin recompilar ni reempaquetar.
- No commitear las skills modificadas hasta que el dueño lo pida.
- El documento del barrido de 1CatRT del 22-dic (`/srv/llm-models/ninfer-coder390/docs/sweep-upstream-motores-20261222.md`) queda sin commit, igual que los del 20 y del 21: el índice del repositorio de campaña tiene trabajo ajeno a medio preparar.
- Tras D12, el guion que descarga el paquete oficial no compila por sí solo si el binario no arranca: lo registra y la compilación se lanza a mano desde el tag.
- Fase C aplicada en caliente, sin ventana ni parada de producción (es un cambio de reloj reversible con LHU en marcha).
- `LHU_CLK_IDLE` también a 1402 MHz (se mantiene la orden «SIEMPRE al max»: mismo reloj en reposo y en carga).
- `persist.env` actualizado a 1402 por coherencia aunque el puente que lo lee (`gpu-power-limits.sh`) hoy no aplica nada.
- Umbral verde del panel de reloj SM de Grafana subido de 1275 a 1402, para que una caída al valor viejo se vea en amarillo.
- Autoensayo del arnés corregido (crea `.venv` además de `.venv-161-prod`): fallaba desde que se borró su directorio temporal, no por el cambio de base.
- D19 (supuesto, 22-dic 22:50 UTC): 1CatRT con Muse en una GPU se mide con sus dos variantes (`tune-c1m0` y `tune-fp16`) al final de la ventana; si su caché no da para 45k, queda descartado para ese uso.

## Delegated

- (ninguna todavía)

## Out of scope

- Cambiar el hardware de GPU: no hay más VRAM que la instalada.

## Execution order

1. Fase 0 sin GPU: clonar y compilar volta-revival-35B y volta-revival-dense (contenedor CUDA 12.8), conversión en seco y en CPU del checkpoint VOLTA de Qwen4 por la ruta GGUF, descarga del artefacto de Muse de WaveCut; clonar y compilar ninfer-all con SHA fijado y descargar los artefactos de WaveCut (IQ4_XS, LoRA, IQ3_XXS sin censura, Muse, tabla n-gram).
2. Arnés: patas TP1 con GPU fija por pata, modo de dos patas a la vez en GPUs distintas, prueba en seco.
3. Ventana 1 (unas 2,5 h): volta-revival-35B con Qwen4 sin censura, volta-revival-dense con Muse, ninfer-all con Qwen4 IQ4_XS+MTP y LoRA, ninfer-all con Qwen4 IQ3_XXS, ninfer-all con Muse.
4. En paralelo: lapilli v0.16 compilado para Linux, pack oficial y pack sin censura; packs TP1 de 1CatRT y `onecat plan --tp 1`.
5. Ventana 2 (unos 90 min): lapilli, 1CatRT en TP1 y la mejor pareja a la vez con diez turnos de agente sobre 45k.
6. Informe con la tabla medida y decisión de Joker sobre la combinación; sin conmutar producción.
