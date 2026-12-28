# Decisions — Por dónde seguimos tras el barrido del 28-dic-2026 (1CatRT, upstream y casa)

- Date: 2026-12-28
- Goal: decidir todo lo pendiente que dejó el barrido del 28-dic (upstream #2351, documento de barrido, recordatorios a mantenedores, reinicio del 27-dic) y ejecutar lo aprobado sin tocar producción.
- Log path: este fichero (`/srv/repos/1Cat-vLLM/.decisions/por-donde-seguimos-20261228.md`).
- Regla de Joker (literal, 26-dic-2026): «Siempre usa @grill-me para las decisiones que sean para mi».
- Entrada: orden de Joker (28-dic-2026): «@grill-me vamos con todas las decisiones pendientes».

## Verified facts

Cada hecho con su evidencia, para poder re-comprobarlo sin preguntar. Comprobados el 2026-12-28 salvo indicación.

- `main` de 1CatRT en `008994d2ff` (27-dic 20:35 UTC); 1 commit desde el corte incremental `f026ae7546` (#2345, PP4×TP4); 54 desde `v2.1.0` (`256a7a2551`); 71 desde producción (`f5c922555d`); sin tags ni releases nuevos; ABI 20401 en el tip — evidencia: `git -C /srv/repos/1Cat-vLLM log --oneline f026ae7546..upstream/main`, `rev-list --count`, `csrc/core/include/onecat/types.h:16`.
- Nuestro issue #2351 recibió el 28-dic 02:09 UTC un comentario del contribuidor `DT-HJ`: la regresión de decode a un flujo en TP2 por PCIe se bisecta en dos efectos aditivos del PR #2287 que cubren el 93–99 % de la pérdida: (1) `comm->has_nvlink_p2p=false` apaga `1stage_push_sandwich_norm` y `p2p_ll_allreduce` (`csrc/core/comm/nvlink_comm_init.cu:1481`, `has_nvlink_p2p = is_nvlink_fast`); (2) `csrc/sm70/kernels/gemm/nvfp4_qpn2_sota.cu:1142` pasa `o_proj` y `mlp_down_proj` de `SK=8` a `SK=16` en `M<=8`. Muse-Glimmer c=1: 251,1 tok/s en `f026ae7546`, 295,6 con los tres ajustes, 299,3 en su base. No probó Qwen4. Deja dos preguntas al mantenedor, sin respuesta — evidencia: `gh api repos/1CatAI/1CatRT/issues/2351/comments`.
- El comentario de `DT-HJ` no enlaza ningún repositorio o rama (sin URLs): su parche no está publicado y hay que escribir el nuestro — evidencia: `gh api repos/1CatAI/1CatRT/issues/2351/comments --jq '.[].body' | grep -o -E 'https?://[^ )\`]+'` (sin resultados), comprobado de nuevo a las 10:35 UTC (1 comentario, sin actividad nueva).
- En `upstream/main`, `is_nvlink_fast = (all_p2p && native_atomic_mesh) || dual_island_p2p` (`nvlink_comm_init.cu:1278`); de él salen `alloc_push` y `alloc_ll_ar` (líneas 1296–1297, sólo para 2, 4 u 8 ranks) y `has_nvlink_p2p` (línea 1481). Un opt-in por PCIe tiene que activar esa cadena, no sólo la bandera — evidencia: `git -C /srv/repos/1Cat-vLLM show upstream/main:csrc/core/comm/nvlink_comm_init.cu | sed -n '1270,1300p;1468,1484p'`.
- La mitigación de `DT-HJ` (`ONECAT_ALLOW_PCIE_P2P=1`) no existe en upstream: es un parche de su fork. En `upstream/main` sólo hay dos envs de transporte, `ONECAT_COMM_TRANSPORT_PCIE_HOST_MAPPED` y `ONECAT_COMM_TRANSPORT_PCIE_DIRECT_P2P` — evidencia: `git grep -n -E 'ONECAT_ALLOW_PCIE_P2P|ALLOW_PCIE_P2P' upstream/main -- csrc crates` (sin resultados).
- Producción (`f5c922555d`, 24-dic) y fallback (`72fbcb690`) son anteriores a #2287 (fusionado 27-dic 10:03 UTC): la regresión no les afecta — evidencia: fechas de los commits y del PR.
- Nuestras issues abiertas en 1CatRT: #2351 (sin respuesta del mantenedor), #1938 (último movimiento 22-dic 15:00 UTC; la aceptación de DFlash2 depende de los pesos del borrador y mueve la calidad de 206 a 176 sobre 249) y #1793 (11-dic 18:09 UTC; caché KV int8 da respuesta errónea con Qwen4 NVFP4 en TP2). #1940 (P2P por PCIe) y #1899 (línea Python) son de `xaksh` y `MairuFrost`: vigiladas, no nuestras — evidencia: `gh api repos/1CatAI/1CatRT/issues/<n>`.
- Nuestro issue #4 de `FBR-ROM/FBR-RAM-Downloader` (22-dic): abierto, 0 comentarios — evidencia: `gh api` del subagente de sólo lectura (28-dic).
- Los builds con los que se podían re-probar #1938 y #1793 (v2.1.0, `main1226`, `main1227`) se borraron en la limpieza del 28-dic; se conservan recetas y huellas — evidencia: `/srv/llm-models/ninfer-coder390/CLEANUP_AUDIT_20261228.md`.
- Unidad de producción `onecat-vllm-prod.service`: `RUNTIME=/srv/llm-stack/onecat-v2-muse-20261224`, `KV_CODEC=fp8`, `MTP_STEPS=7`, `CONCURRENCIA=8`; sin `MAX_BODY_MB` (defecto 256 en `serve-prod.sh:54`) y sin `ONECAT_GLIMMER_MAX_IMAGE_TOKENS` (defecto 4096 = 4,19 MP por imagen); la palanca existe en `f5c922555d` (`crates/onecat-vision/src/muse_glimmer_layout.rs:21`) — evidencia: `systemctl cat onecat-vllm-prod.service`, `~/services/onecat-v2-prod/serve-prod.sh:50-54,121`, `git grep` sobre el commit de producción.
- `serve-prod.sh` pasa al contenedor las variables una a una (`-e ONECAT_LOCK_TABLE=... -e ONECAT_LOCK_THREADS=...`, línea 93); `MAX_BODY_MB` lo lee el propio guion en el host (línea 54) y lo pasa como `--max-body-mb`. Un tope de píxeles exige añadir un `-e` al `docker run`; un tope de bytes, sólo la unidad. Sus pruebas: `switch_test.sh` (44) y `muse_test.sh` (26) — evidencia: `~/services/onecat-v2-prod/serve-prod.sh:54,92-93,121-123`.
- Unidad del fallback `onecat-vllm-prod.service.v2`: `MAX_BODY_MB=32` desde el 28-dic 01:20 UTC, efectivo en su próximo arranque — evidencia: `~/services/onecat-v2-prod/onecat-vllm-prod.service.v2:27`.
- Aritmética de la zona de visión en producción (cálculo nuestro sobre la medición del autor del #1956, ~300 KB por token; no observado por nosotros): al tope de hoy, 4.096 tokens ≈ 1,2 GiB por imagen; el margen libre es de ≈5,3 GiB por GPU; 4 imágenes al tope en un mismo paso pasan (banco), 5 o más lo exceden. Con 2.048 tokens (≈2,1 MP: una captura de 1920×1080 = 2,07 MP entra sin reescala) ≈ 0,6 GiB por imagen; con 1.024 (≈1,05 MP), ≈ 0,3 GiB.
- Las 299 tok/s de `DT-HJ` con Muse no son comparables con nuestras 142–146 (medición `onecat bench`, KV NVFP4, reloj a 1290 MHz, fork propio); el borrador sí está activo en producción (`MTP_STEPS=7`) — evidencia: comentario de #2351 y variables de la unidad.
- Reinicio del host del 27-dic: ~~apagado ordenado solicitado a logind a las 03:45:00 UTC sin `sudo reboot` registrado; iniciador no identificado; ocho scripts de vigilancia contienen órdenes de reinicio y sus condiciones no están leídas~~. **Corrección (28-dic, agente de sólo lectura y comprobación del padre)**: fue un reinicio **planificado y votado por el dueño**. El temporizador transitorio root `alfred-reboot-k56.timer` disparó `alfred-reboot-k56.service` («Pick G2/8-B reboot kernel 7.0.0-56 (rollcall 26-dic)») a las 03:45:00.336 UTC; paró `vllm8009-watchdog.timer` y pidió a logind el reinicio («The system will reboot now!» a las 03:45:00.376); arranque a las 03:48:58 con `Linux 7.0.0-56-generic`. Los ocho scripts sólo detectan o mencionan arranques; sin `dpkg` ni `unattended-upgrades` — evidencia: `journalctl -b -1 -o short-precise --since '2026-12-27 03:44:59' --until '2026-12-27 03:45:01'`, `uname -r`, `~/.openclaw/workspace/memory/2026-12-27.md:40`, informe `/tmp/opencode/sweep-20261228/reboot-27dic.md`.
- Repo de documentos `/srv/llm-models/ninfer-coder390`: en local sólo la rama `feat/ab-decisivo-rag-calidad` (`eaeb167`, sin remoto de seguimiento; GitHub la rechaza por packs de más de 100 MB); la rama limpia publicada `docs/campana-1cat-sin-packs` (`653543cf`) existe sólo en GitHub. Hay 14 cambios staged y 22 unstaged de antes en ese repo (resultados del A/B, README de 28-nov, `.gitignore`) — evidencia: `git status -sb`, `git branch -vv`, `git diff --cached --stat`.
- La serie `docs/sweep-upstream-motores-*.md` termina el 26-dic; el barrido incremental del 27-dic está en `.decisions/por-donde-entramos-20261226.md` y el del 28-dic sólo en el chat y Engram; datos en `/tmp/opencode/sweep-20261228/` (`a-1catrt-hf.md`, `b-resto.md`, `reboot-27dic.md`) — evidencia: `ls docs/`, `ls /tmp/opencode/sweep-20261228/`.
- Último pack de 1CatRT: `research/repomix/1cat-rt-main-remote-20261226.md` (24.095.467 B, tip `dda0dd0ef4`); `main` va 20 commits por delante (criterio de la skill: ≥10) — evidencia: `find research/repomix -name '1cat*'`, `git rev-list --count dda0dd0ef4..upstream/main`.
- Ventanas previas de referencia: cuatro patas sobre `main@f026ae7546` el 27-dic de 21:45 a 23:07 UTC (82 min, 7 de espera por la puerta de tráfico); combinada de 66 min; de una pata, 20 min. Producción siempre devuelta `active`, health 200 — evidencia: `.decisions/por-donde-entramos-20261226.md`.
- En `1Cat-vLLM` `main`, sin confirmar: `.atl/.skill-registry.cache.json`, `.atl/skill-registry.md`, `.gitignore` — evidencia: `git status -sb`.

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-28 | ¿Cómo se impulsa el arreglo de la regresión de TP2 por PCIe (#2351)? | «opción 1 y opcion 2» | Respuesta libre del dueño: responder con nuestros datos y, además, compilación local de prueba con los dos ajustes de `DT-HJ` |
| D2 | 2026-12-28 | ¿Se escribe el documento de barrido del 28-dic y dónde queda? | «Documento y pack en local (Recommended)» | Mantiene la serie canónica y es reversible, sin gastar un push |
| D3 | 2026-12-28 | ¿Se recuerdan a los mantenedores #1938, #1793 y FBR #4? | «Recordar las tres (Recommended)» | Coste mínimo y #1938 toca la calidad de producción |
| D4 | 2026-12-28 | ¿Qué se hace con el reinicio del 27-dic? | (no preguntada: cerrada por hecho) | Reinicio planificado y votado por el dueño en el rollcall del 26-dic (G2/8, opción B) para arrancar el kernel 7.0.0-56 |
| D5 | 2026-12-28 | ¿Cuándo se abre la ventana de medición del build con el opt-in? | «En cuanto esté listo» | Respuesta libre del dueño: abrir la ventana hoy en cuanto termine el preparativo y la puerta de tráfico se despeje, aunque sea de día |
| D6 | 2026-12-28 | ¿Se aplican a producción los topes de imagen al cerrar esa ventana? | «2048 tokens y 64 MiB (Recommended)» | Una captura de 1080p entra sin reescala y el margen pasa de 4 a 7–8 imágenes al tope |
| D7 | 2026-12-28 | Cierre de la ronda: ¿se confirman las decisiones, los supuestos y el orden de ejecución? | «Confirm and execute (Recommended)» | Todas las decisiones tomadas; producción sólo se para una vez, con vuelta garantizada |
| D8 | 2026-12-28 | ¿Pasa el fallback de Qwen4 a `main` con opt-in? | «No ahora; esperar a upstream (Recommended)» | Un parche local en el fallback se paga en cada actualización; el mixto −20 % no cumple el espíritu del criterio |
| D9 | 2026-12-28 | ¿Pasa producción (Muse) a `main` con opt-in? | «Aclarar el hueco 299 vs 142» | Respuesta libre: antes de decidir, aclarar con `DT-HJ` su medición (299 tok/s con `onecat bench` frente a 142 a 146 por HTTP); si es configuración de serving, puede haber margen sin cambiar de build |
| D10 | 2026-12-28 | ¿Cómo se propone el opt-in a upstream? | «Abrirlo ya» | Preparar y abrir el PR ahora, enlazando el #2351, con los avisos corregidos; aceptado el riesgo de las reglas del repo (issue con `status:approved`) |
| D11 | 2026-12-28 | ¿Se corrigen ahora los avisos de la revisión? | «Corregir los tres en la rama (Recommended)» | Pequeños, el `getenv` está en la ruta caliente y el PR nace limpio |
| D12 | 2026-12-28 | ¿Se commitean y publican los registros de la ronda? | «Commit de los dos y push (Recommended)» | Igual que esta mañana (D3); las decisiones y la evidencia quedan fuera de este host |
| D13 | 2026-12-28 | ¿Cuándo se arregla el tope de 600 s del arnés? | «Arreglarlo ahora» | Subir el tope a 1200 s y localizar el PID del motor, con prueba; se valida en la próxima ventana |
| D14 | 2026-12-28 | ¿Cómo se aclara el hueco 299 frente a 142 tok/s antes de decidir sobre producción? | «Medir en ventana de una pata» | Banco propio con `onecat bench` sobre el build de producción y el de opt-in; parada de unos 20 min en horario de día, aceptada en la opción |
| D15 | 2026-12-28 | Cierre de la ronda 2: ¿se confirman las decisiones, los supuestos y el orden de ejecución? | «Confirm and execute (Recommended)» | Todas las decisiones tomadas y cada paso lleva su verificación |
| D16 | 2026-12-28 | ¿Se abre el PR del opt-in tal como está (verificado y con la revisión nativa aprobada)? | «corrige los 2 avisos antes y luego la opcion 1» | Respuesta libre del dueño: corregir primero los dos avisos (paso de CI que exija ambas pruebas y registro de la activación del opt-in), repasar la verificación y la revisión, y después abrir el PR con los avisos restantes como seguimiento |
| D17 | 2026-12-28 | (D9, tras aclarar el hueco) ¿Pasa producción (Muse) a `main` con opt-in? | «main + opt-in, contexto automático» | Respuesta libre del dueño: conmutar producción a `main@008994d2ff` + parche de clave + opt-in, con contexto automático; se ejecuta con el flujo de `cambiar-produccion-llm` en ventana |
| D18 | 2026-12-28 | Probar el relevo del 2-step del decode (PR #2294, escala del selector DFlash2; hasta un 18 % según su autor; hoy aceptamos ~5,8 tokens por ronda, techo K=7) | «procede con los siguientes pasos y prueba … Esperar a que upstream lo fusione o probarlo en ventana, revisa las issues y si hay novedades en 1catrt» | Orden del dueño: barrer novedades y probar #2294 en ventana. Barrido (gentle-ai-explore): #2294 ya está fusionado en `main` (`accede807`, 12:39 UTC; 3 ficheros Rust de `onecat-models`, sin cambio de ABI ni pack); `main` (`52387981e0`) no compila en CI (`policy.rs:273`); PR #2380 `MERGEABLE`, sin intervención de mantenedores; sin respuestas de `DT-HJ` ni de `yangzhuxinyzx`. Candidato: motor de producción (`f560bee210`) + cherry-pick de `accede807`; banco de decodificación primero y ventana A-B-A por HTTP si hay ganancia |
| D19 | 2026-12-28 | ¿Adopta producción el PR #2294 (escala del selector DFlash2)? | «Conmutar ahora (Recommended)» | Ventana A-B-A: 180,1 tok/s a un flujo frente a 140,7 y 140,0 de la referencia repetida (+28 %), 529,2 frente a 478,5 a seis (+11 %), calidad 248/249 en ambos pases frente a 247/247; conmutada a las 22:50 UTC |

## Assumed defaults

Reversibles e internos; tomados sin preguntar. Se vuelven a listar al cierre.

- `/tmp/opencode/sweep-20261228/` se conserva hasta cerrar D2 y se borra después.
- La respuesta al #2351 (D1) se publica primero con los datos que ya tenemos; el resultado de la medición va en un segundo comentario que se enseña al dueño antes de publicarlo.
- El build de prueba (D1, opción 2): `main@008994d2ff` + el parche de clave + un parche propio de opt-in, en una rama local del fork sin publicar. Dos envs independientes, con los nombres de `DT-HJ` donde existen: `ONECAT_ALLOW_PCIE_P2P=1` (fuerza `is_nvlink_fast` sólo con P2P verificado, lo que activa `alloc_push`, `alloc_ll_ar` y `has_nvlink_p2p`) y un segundo para volver a `SK=8` la rama de `nvfp4_qpn2_sota.cu:1142`. `p2p_top1x_argmax_kernel` se mantiene vallada (`FENCED_TX=true`), como hizo `DT-HJ`, porque el P2P por PCIe no garantiza átomicas nativas.
- Diseño de la ventana de medición: cuatro patas, como la del 27-dic: producción actual (referencia), Muse sobre `main` + opt-in, Qwen4 sobre `main` + opt-in y Qwen4 sobre el mismo binario con el optin apagado (control propio, porque `DT-HJ` no probó Qwen4). Correctitud: banco de calidad a un flujo y a seis, aceptación media de DFlash2 y tanda de visión. Nunca se conmuta producción.
- Los packs ABI 20401 se regeneran con las recetas rescatadas (`/srv/build-1cat/build-v2/logs-20261220/candidatos-descartados-20261228/recetas.md`); hay 966 GB libres en `/srv`.
- El commit del documento de barrido incluye sólo el fichero nuevo; los 14+22 cambios pendientes del repo de documentos y los 3 de `1Cat-vLLM` no se tocan.
- Los comentarios en upstream van en inglés, desde `SabaTech-dev`, con barrido de privacia y enseñados al dueño antes de publicar (como D8 del 27-dic).

## Delegated

Ninguna.

## Out of scope

- Abrir una ventana de producción sólo para los topes de imagen (D2 del 28-dic); la ventana de medición de D1 sí es una parada de producción, y por eso D6 pregunta si los topes van con ella.
- Resolver los cambios pendientes del repo de documentos — pertenecen a otra ronda.
- Límite de cuerpo en LiteLLM — no comprobado si la versión 1.113.5 lo ofrece.
- Publicar la rama del build de prueba o abrirla como PR upstream — se decide con los datos de la medición.
- nvdriver (no adoptar; HBM a 1053 MHz como máximo) y el arreglo de `api24` del arnés (opción C de D12, no elegida el 26-dic).

## Execution order

Confirmada por el dueño el 28-dic-2026 (D7). Detalle y evidencia en `odd/tasks/optin-pcie-tp2-main1228.md`.

1. **D2, documento y pack**: `docs/sweep-upstream-motores-20261228.md` y pack `1cat-rt-main-remote-20261228.md` en el checkout de documentos; commit local sólo del documento en `feat/ab-decisivo-rag-calidad`.
2. **D1 y D3, textos upstream**: redactar los cuatro comentarios en inglés (respuesta al #2351; recordatorios en #1938, #1793 y FBR #4), barrido de privacia y enseñárselos al dueño antes de publicar.
3. **D1, preparativo del build**: rama local desde `main@008994d2ff` + parche de clave + parche opt-in; build (~30 min); packs ABI 20401; perfiles del arnés, autopruebas, lanzador y ensayo en seco. Sin publicar la rama.
4. **D5, ventana**: abrirla hoy en cuanto el preparativo esté listo y la puerta de tráfico se despeje (`GATE=wait`); cuatro patas; producción devuelta siempre `active`, health 200; sin conmutar.
5. **D6, topes de imagen** con `cambiar-produccion-llm`: cambio respecto al texto de la opción, anunciado en el cierre y confirmado — se aplican **al abrir la ventana**, no al devolverla, para parar producción una sola vez; la pata de referencia ya corre con ellos y su banco de visión los valida; copia previa de la unidad y de `serve-prod.sh` para volver atrás.
6. **Cierre**: registro de decisiones, Engram y ficha de estado; borrar `/tmp/opencode/sweep-20261228/`.
7. **Segundo comentario en #2351** con la medición, enseñado antes de publicarlo.

Ejecución iniciada a las 10:55 UTC del 28-dic-2026.

## Avance de la ejecución (28-dic-2026)

- **D2, hecha (12:27 UTC).** `docs/sweep-upstream-motores-20261228.md` commiteado en `f0f35b0` (`feat/ab-decisivo-rag-calidad`, sólo ese fichero); pack `research/repomix/1cat-rt-main-remote-20261228.md` (29.881.911 B, tip `008994d2ff`, ABI 20401), sin versionar. Assess `passive`, `review_due: false`.
- **D1, preparativo hecho y verificado.** Rama `exp/optin-pcie-tp2-main1228` (binarios desde `f560bee210`; `c4e763b738` sólo pruebas); build ABI 20401; packs y runtimes `*-main1228-optin-20261228`; verificador independiente con 0 bloqueos; revisión nativa aprobada y quemada (`review-cd57e9fc6b5d417e`).
- **D5, hecha (13:43–15:03 UTC).** Intento 1 (13:32): fallo del arnés en el prechequeo (`env` como ejecutable de las patas opt-in), sin tocar producción. Corregido y cubierto por prueba. Intento 2: 80 min, `FALLOS=0`, salud `OK` ×4. Resultado: con el opt-in, Qwen4-35B-A3B +5,0 % a un flujo sobre el mismo binario sin opt-in (334,3 frente a 318,3) con calidad idéntica; Muse-Glimmer 137,5 frente a 134,8 de producción (el −13 % de `main` sin opt-in desaparece). Detalle en `odd/tasks/optin-pcie-tp2-main1228.md` (L20 y L21).
- **D6, hecha y validada.** `serve-prod.sh` (defecto 4096, `-e`, validación 16–16384) y unidad de Muse (fuente e instalada) con `MAX_BODY_MB=64` y `ONECAT_GLIMMER_MAX_IMAGE_TOKENS=2048`; `switch_test` 44/44, `muse_test` 26/26; la pata de referencia corrió con esos topes en la ventana (visión sin errores) y producción rearrancó con ellos a las 15:00:40 UTC (contenedor `2048`, motor `--max-body-mb 64`, humo con clave `chat` y `vision` PASA). Copias `.bak-20261228-topes`.
- **D1 y D3, pendientes del OK del dueño:** cuatro textos upstream presentados (respuesta al #2351, recordatorios en #1938, #1793 y FBR #4) y el segundo comentario del #2351 con la medición.
- Vigilantes parados antes de cada ventana y reactivados después, ejecutados a mano sin errores; cerradura de ventana liberada; HBM a 1053 MHz y GPU en base al cerrar.
- **Cierre (15:13 UTC).** Fichas de estado, nota diaria, `INFRA.md`, `TOOLS-INVENTORY.md`, `RECETA-PROD-8009.md` (§ -5) y CHANGELOG actualizados; evidencia conservada en `/srv/build-1cat/build-v2/logs-20261220/candidatos-optin-20261228/verificacion-y-revision/`; scratch borrado. Ronda cerrada salvo la publicación de los cinco textos, que espera el OK del dueño.
- **D1 y D3, hechas (15:37 UTC).** OK del dueño a la publicación: respuesta al #2351 y comentario con la medición, recordatorios en #1938, #1793 y FBR #4.

## Execution order (ronda 2, confirmada el 28-dic-2026 ~15:55 UTC)

1. Commit y push de los dos registros de la ronda en `1Cat-vLLM` `main` (D12).
2. Arnés: tope de 1200 s y PID del motor en `api24`, con prueba (D13).
3. PR del opt-in: rama limpia `pr/optin-pcie-tp2` desde `upstream/main`, corrección de los dos avisos del opt-in, prueba registrada, lint, descripción; se enseña al dueño y se abre desde el fork (D10, D11). El aviso del parche de clave, en commit aparte de la rama local.
4. Ventana de una pata con `onecat bench` (variantes para descomponer el hueco) y pata HTTP de referencia para validar el arnés; resultados (D14, D13).
5. Cierre: registros, Engram, ficha de estado; vigilar las respuestas de `DT-HJ` y de los mantenedores (D8, D9).
- **D10, D11 y D16, hechas (17:00 UTC).** Dos avisos corregidos, revisión nativa aprobada tras una corrección validada y, con la confirmación del dueño, PR abierto: https://github.com/1CatAI/1CatRT/pull/2380 (rama `pr/optin-pcie-tp2`, 8 commits, 9 ficheros, +310/−6, sin el parche de clave). Dos avisos no bloqueantes quedan como seguimiento en el mismo PR.
- **D14, hecha (17:33 UTC).** Ventana del banco con datos: producción en sólo decodificación 309,9 tok/s a un flujo (309,9 con contexto automático; 308,9 con 1M) y 656,4 a seis; con el opt-in 329,7 (+6,4 %) y 713,0 (+8,6 %). El hueco frente a los 299 de `DT-HJ` es método de medición: no hay margen oculto de configuración en producción. Queda por decidir D9 (si producción pasa a `main` con opt-in).
- **D17, hecha (19:27 UTC).** Producción conmutada a `main@008994d2ff` + parche de clave + opt-in (build `f560bee210`, ABI 20401), contexto automático, con los topes 64/2048; health 200 a los 66 s; humo con clave `chat` y `vision` PASA; vigilia reactivada. Marcha atrás en `odd/tasks/optin-pcie-tp2-main1228.md` (L30).
- **D18 y D19, hechas (22:51 UTC).** Banco de sólo decodificación (21:43–21:49, con puerta forzada por orden expresa: «dale»): #2294 da +43 % a un flujo (330,3 → 473,3) y +30 % a seis, aceptación 5,77 → 7,57 tokens por ronda. Ventana A-B-A por HTTP (21:51–22:40, `FALLOS=0`, salud OK ×3): 180,1 / 529,2 / 248-248 frente a 140,7 / 478,5 / 247-247 y 140,0 / 475,9 / 247-247. Producción conmutada al runtime `onecat-v2-muse-optin2294-20261228` (build `c1ea821094` = `f560bee210` + `accede807`): health 200 a los 70 s; humo con clave `chat` y `vision` PASA. Copias `.bak-20261228-2294` (unidad fuente, instalada y `muse_test.sh`, whose A10 ahora apunta al runtime nuevo).
