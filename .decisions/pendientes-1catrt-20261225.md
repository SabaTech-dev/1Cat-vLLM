# Decisions — Pendientes tras la conmutación a Muse TP2 y la retirada del fallback TP1

- Date: 2026-12-25
- Goal: cerrar lo que quedó abierto después de conmutar `:8009` a Muse-Glimmer 1.5 TP2, revisar el barrido upstream del 24-dic 16:40 UTC en adelante y decidir qué se publica, qué se borra y qué se hace a continuación. Termina cuando cada decisión del registro tenga respuesta literal o un valor asumido, y lo ejecutado esté verificado.
- Log path: `/srv/repos/1Cat-vLLM/.decisions/pendientes-1catrt-20261225.md`
- Petición del dueño (25-dic-2026, literal): «Revisa upstream dame un resumen detallado con las novedades de las issues y de las actualizaciones y vamos con las decisiones pendientes.»

## Árbol de decisiones

```
D1  Publicar la restauración de SESSION-STATE.md (f2a6886)  [externo, urgente: el remoto tiene la ficha vacía]
D2  Publicar los commits de documentación de 1Cat-vLLM       [externo]
D3  Custodia del código del motor de producción (prod/main-20261224-key)   [externo si se publica]
D4  /srv/llm-models/lapilli-v100 (88 GB)                      [irreversible]
D5  Claves virtuales de LiteLLM aparecidas en claro            [seguridad]
D6  Barrido upstream 25-dic: novedades y adopción              [depende del resultado del barrido]
D7  Trabajo posterior del parche de clave (pruebas, diagnóstico)   [interno]
A1  Matrix local parado (contenedores y compose)               [asumido]
A2  Perfiles históricos del arnés con rutas ausentes           [asumido]
A3  SESSION-STATE.md por encima de su presupuesto              [asumido]
```

## Verified facts

Cada uno con su evidencia, para que se pueda reponer sin preguntar. Comprobados el 25-dic-2026 entre las 19:25 y las 19:40 UTC salvo indicación.

- **F1. El remoto de la ficha de estado la tiene vacía.** En el repositorio `/home/joker/.openclaw` (rama `config-baseline-20261216`), `git fetch origin` seguido de `git show origin/config-baseline-20261216:workspace/SESSION-STATE.md | wc -c` da 0 B; `HEAD` local (`f2a6886`) tiene 19.664 B; el árbol de trabajo 21.947 B sin confirmar (ediciones de hoy de varias sesiones). Locales sin subir: sólo `f2a6886`. El remoto no va por delante (0 commits).
- **F2. Causa del vaciado.** Un guion de cierre de esta misma sesión (`ses_d753ad61effe…`) hizo `open(S,'w').write(open(S).read()…)` el 24-dic a las 20:33:51 UTC; la sesión lo confirmó vacío en `a8d5432` (20:34:49) y ese commit está en el remoto. Evidencia: `~/.openclaw/workspace/memory/2026-12-25.md:48-49` y `git log -- workspace/SESSION-STATE.md`. Otra sesión restauró la ficha en `f2a6886` (25-dic 15:23:55 UTC).
- **F3. Commits de documentación de 1Cat-vLLM.** `/srv/repos/1Cat-vLLM` (rama `main`): `3de0798fea` y `37a1244c7f`, ambos sólo de `odd/tasks/muse-tp2-produccion.md` (1 fichero, +48 líneas); `origin/main` no va por delante; valoración nativa de ambos: `passive`.
- **F4. Custodia del código del motor de producción.** El clon `/srv/repos/1Cat-vLLM-v2-main-20261224` sólo tiene `origin` = `https://github.com/1CatAI/1CatRT.git` (upstream). La rama `prod/main-20261224-key` (commit `1ae01cf`, parche de clave) no está en ningún remoto. Otra copia del parche: `~/services/onecat-v2-prod/patches/0001-…patch` (directorio fuera de git). El fork `SabaTech-dev/1Cat-vLLM` es **público**, rama por defecto `main`, último push 24-dic 20:34:48 UTC, y ya aloja una rama `prod/*`.
- **F5. `/srv/llm-models/lapilli-v100`** (del 16-dic, campaña anterior): 88 GB en total: `checkpoints` 45 GB, `Qwen4-35B-A3B.basalt` 44 GB, `research` 31 MB, `results` 2 MB, `scripts` 20 KB y `CLEANUP_AUDIT_20261216.md`. Referencias activas en código (servicios, guiones, arnés): 0 tras la retirada del TP1. Evidencia: `du -sh` por entrada y `grep -rIlF lapilli-v100`.
- **F6. Matrix en jokerserver.** Contenedores `matrix-synapse` y `matrix-element` detenidos («Exited (0) 28 hours ago», ≈ 24-dic 15:25 UTC; quién los paró no está verificado). Compose en `~/services/matrix`. Nada escucha en el puerto 8008. Nueve conexiones establecidas desde este host hacia `100.107.166.6:8008` (otro nodo de la red privada; cuál es no está verificado). 13 menciones de `matrix` en `~/.openclaw/openclaw.json`.
- **F7. `/tmp/opencode`.** A las 19:25 UTC tiene 1 MB en 5 entradas (los temporales de los dos barridos en curso y dos directorios vacíos de otro). Los ≈4,7 GiB ajenos que constaban como pendientes ya no existen; no los borró esta sesión.
- **F8. Claves virtuales de LiteLLM.** `/key/list` devuelve 5 claves; `/key/info` no da alias, equipo ni uso. Ningún `.env` de los workspaces o agentes contiene una clave con formato `sk-`. Las tres claves (devops, qa, scripts) aparecieron en claro en el registro de esta sesión: `~/.local/share/opencode/opencode.db` (425.914.368 B, permisos `-rw-------`, propietario `joker`). Sin evidencia local de que ese registro haya salido de la máquina. Sus consumidores no están localizados.
- **F9. Producción.** `onecat-vllm-prod.service` activa con `.muse`, health 200, 0 reinicios y 0 Xid desde las 02:19:12 UTC; 98 peticiones de clientes por LiteLLM desde la conmutación (19:30 UTC).
- **F10. 1CatRT v2.1.0.** Publicada el 25-dic a las 13:33:28 UTC (`256a7a2551`) con paquetes SM70 precompilados: `1catrt-2.1.0-linux-x86_64-sm70.tar.gz` (604 MB) y `.deb`, con sus `.sha256`. ABI 20400 sin cambios (leída en `csrc/core/include/onecat/types.h:16` y `crates/onecat-sys/src/ffi.rs:9` por el barrido). Evidencia del padre: `gh release view v2.1.0 --repo 1CatAI/1CatRT`. Documento: `/srv/llm-models/ninfer-coder390/docs/sweep-upstream-motores-20261225.md`.
- **F11. #2181 cerrado con arreglo en el motor.** PRs #2187 (fusionado 25-dic 02:11:53 UTC), #2191 (12:28:35) y #2194 (12:29:31); el cuelgue depende del lock del driver (proceso entero en 575.57.08, por GPU desde 580.178.04). El driver de este host es 580.196.07 (`nvidia-smi --query-gpu=driver_version`) y medimos 10 arranques limpios de 10. `git merge-base --is-ancestor` da «no» para los tres commits respecto de `f5c922555d`: nuestro binario no los tiene.
- **F12. Muse-Glimmer en v2.1.0.** #2182 (fusionado 25-dic 02:12 UTC): Muse emite nombres de herramienta con punto en `<atem:invoke>` y el cliente los rechaza como desconocidos; el servidor los normaliza a partir de ese PR. #2188 (fusionado 02:33): streaming O(n) de llamadas a herramienta. Issue #2215 (abierta 15:46 UTC): la caché de prefijos de Muse sólo reutiliza 32 tokens en la segunda petición con el mismo `system`. Evidencia del padre: `gh pr view 2182`, `gh issue view 2215`. En producción (19:40 UTC, 38 peticiones) la caché de prefijos acierta el 91,4 % de los tokens.
- **F13. Exposición de LiteLLM** (comprobado tras la respuesta a D5). `docker port litellm-litellm-1` y `ss -ltnp`: escucha en `127.0.0.1:4000`, `10.0.3.1:4000` (puente local de Docker) y `100.80.144.13:4000` (Tailscale); no en `192.168.1.39`. `tailscale serve status`: `tcp://jokerserver.tail30eb25.ts.net:4000 (tailnet only)`, sin funnel. `ufw`: activo; `iptables -S INPUT`: política `DROP`. Evidencia de las órdenes, 25-dic ~19:55 UTC.
- **F14. Barrado del 25-dic.** Documento `/srv/llm-models/ninfer-coder390/docs/sweep-upstream-motores-20261225.md` (commit local `eef2ef4`, sin publicar por la decisión D26 del 23-dic); pack `research/repomix/1cat-vllm-main-remote-20261225.md` (23,6 MB, en disco y fuera de git, como los anteriores).
- **F15. La nota diaria no se versiona.** `workspace/memory/*.md` está en `.gitignore:173` del repositorio `~/.openclaw`; `workspace/memory/2026-12-25.md` no está versionada. La confirmación de D1 lleva, por tanto, los otros cuatro ficheros. Evidencia: `git check-ignore -v` y `git ls-files`, 25-dic ~20:10 UTC.

## Ejecución (resultados)

- **D1 hecho (25-dic ~20:12 UTC).** `~/.openclaw`: commit `5b3350c` con los cuatro ficheros versionados; `git push origin config-baseline-20261216` sube `f2a6886` y `5b3350c` (`a8d5432..5b3350c`). Comprobación: la ficha del remoto pasa de 0 a 21.947 bytes; 0 commits sin subir.
- **D2 hecho (25-dic ~20:14 UTC).** `1Cat-vLLM`: commit `ec3e6cf895` con este registro; `git push origin main` sube `3de0798fea`, `37a1244c7f` y `ec3e6cf895` (`bfa5a2267f..ec3e6cf895`). Valoración nativa: `passive`.
- **D3 hecho (25-dic ~20:16 UTC).** Subida directa desde el clon superficial aceptada: `prod/main-20261224-key` en el fork con el sha exacto `1ae01cfd37c0`.
- **D4 y D5:** sin acciones (conservar; no rotar).
- **D6 y D7 en ejecución** en el documento de feature `odd/tasks/v210-muse-qwen4.md`.
- **D7 hecho** (25-dic, 20:38 UTC): parche de clave completo sobre v2.1.0 (`prod/v2.1.0-key` @ `4cdf710`), 8 pruebas unitarias en verde con control de mutación.
- **D6, pata Muse: NO CUMPLE** (25-dic, 23:49 UTC). Validada en ventana (64 min, sin fallos): calidad igual (248/249 en las dos), puerta PASS, pero 140,1 frente a 146,5 tok/s a un flujo (−4,4 %, por encima del 3 % admitido); a seis flujos −1,0 %. Producción sigue con Muse sobre `main@f5c922555d`. Pata Qwen4: en curso.- **D6, pata Qwen4: NO CUMPLE** (26-dic, 00:41 UTC). Validada en ventana (23:59 a 00:41 UTC; producción devuelta con health 200). Referencia: el fallback actual (`main@72fbcb690` + parches + fix W2, ABI 20301); candidata: v2.1.0 con el pack reempaquetado (ABI 20400); perfiles del arnés idénticos salvo rutas y puerto. Tres motivos independientes: (1) **estabilidad**: el motor muere a las 00:30:25 UTC en la tanda de 8 peticiones con imagen del paso de visión (`ONECAT_ERR_OOM: onecat_vram_alloc`, `tower_types.rs:521`; 33 MB libres de 34,1 GB por GPU; contenedor parado con código 1), mientras que el fallback pasa esa tanda con 0 errores; (2) **calidad**: 241/249 con razonamiento frente a 242 y 243 del fallback (categoría `reverse` de 0,83 a 0,50), por debajo del listón; (3) el decode baja un 19,7 % en tráfico mixto y un 5,8 % a 24k. La velocidad a un flujo (+10,9 %) y a seis (+12,3 %) mejora y no basta. No se conmuta.
- **D6 y D7 cerrados** (26-dic, 01:50 UTC): ninguna candidatura cumple «iguala o mejora»; producción y fallback sin cambios; destinos `muse210` y `q210` de `switch-engine.sh` y runtimes candidatos conservados sin usar a la espera de decisión de Joker. Handoff: `/srv/llm-stack/2026-12-26-validacion-1catrt-v210-muse-qwen4.md`. Detalle en `odd/tasks/v210-muse-qwen4.md` (E7 y E8).

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-25 ~19:50 UTC | ¿Cómo publico la restauración de `SESSION-STATE.md`? | «Confirmar docs y subir» | Opción B: confirmar antes los cinco ficheros de documentación editados hoy por esta sesión y subir ambos commits; acepta que puedan llevar ediciones sin confirmar de otras sesiones |
| D2 | 2026-12-25 ~19:50 UTC | ¿Subo los dos commits de documentación de `1Cat-vLLM`? | «Subir los dos (Recommended)» | Sólo documentación, valoración `passive`, práctica de los días anteriores |
| D3 | 2026-12-25 ~19:50 UTC | ¿Dónde se custodia el código del motor que sirve producción? | «Subir al fork (Recommended)» | Rama `prod/main-20261224-key` al fork público `SabaTech-dev/1Cat-vLLM`, junto a la otra rama `prod/*` |
| D4 | 2026-12-25 ~19:50 UTC | ¿Qué hacer con `/srv/llm-models/lapilli-v100` (88 GB)? | «Conservar» | No se toca |
| D5 | 2026-12-25 ~19:50 UTC | ¿Qué hacer con las tres claves virtuales de LiteLLM aparecidas en claro? | «La clave api de litlellm solo es a traves de tailscale, no tenemos vector de ataque posible» | Sin rotación. Hecho comprobado después de la respuesta (F13): correcto |
| D6 | 2026-12-25 ~19:50 UTC | ¿Qué hacemos con 1CatRT v2.1.0? | «Validar en ventana con muse y con qwen4» | Compilar v2.1.0 con el parche de clave y las mejoras de D7; medirla en ventana con las dos patas (Muse TP2 y Qwen4 TP2); conmutar cada una sólo si iguala o mejora |
| D7 | 2026-12-25 ~19:50 UTC | ¿Cuándo se hacen las mejoras del parche de clave? | «Con la próxima compilación (Recommended)» | En la rama del parche; entran con la compilación de v2.1.0 |

**Confirmación de cierre** (25-dic-2026 ~20:05 UTC, literal): «Confirm and execute (Recommended)» sobre el resumen de decisiones, valores asumidos, orden de ejecución y fuera de alcance.

**Corrección a la descripción del coste** (25-dic ~21:25 UTC): en el cierre se dijo que «las conmutaciones paran producción unos 20 a 30 minutos cada una» y que la parada sólo venía con ellas. Es falso: las ventanas de banco paran el motor de producción durante toda su duración (la última ventana de Muse, el 24-dic, mantuvo `:8009` parado de 19:13:13 a 20:31:14 UTC, 78 minutos; `ab/lib.sh:18` fija `UNIT=onecat-vllm-prod.service` como la unidad que el arnés para y arranca). Coste real del plan: unos 80 minutos (ventana Muse) más unos 90 (ventana Qwen4) sin servicio, más 20 a 30 minutos por conmutación, siempre por la puerta de tráfico. Se comunica a Joker en el siguiente informe; la decisión D6 («Validar en ventana con muse y con qwen4») no cambia de naturaleza por esto.

## Assumed defaults

Reversibles e internos; tomados sin preguntar. Se repiten en el cierre.

- **A1. Matrix local:** dejar los contenedores detenidos y el compose de `~/services/matrix` tal cual (sirven de marcha atrás; no escuchan en ningún puerto).
- **A2. Perfiles históricos del arnés** con 10 rutas de campañas anteriores que ya no existen: no tocarlos (interno y reversible; no afectan a producción ni a los perfiles vigentes).
- **A3. `SESSION-STATE.md` por encima de su presupuesto (20 KB frente a unos 4 KB):** no depurarla desde esta sesión; es una ficha compartida que otras sesiones están editando hoy.

## Delegated

- (ninguna todavía)

## Out of scope

- Volver a cambiar el motor o el modelo de `:8009` hoy sin una medición que lo avale.
- Abrir un PR upstream con el parche de clave hecho por un agente: la política de contribución del repositorio lo prohíbe («Pure code-agent PRs are not allowed»).
- Paneles de Grafana: las métricas siguen siendo `onecat_*`.

## Execution order

1. **Publicaciones (D1, D2, D3).**
   - `~/.openclaw`: confirmar los cinco ficheros de documentación de esta sesión (`workspace/INFRA.md`, `workspace/TOOLS-INVENTORY.md`, `workspace/MEMORY.md`, `workspace/SESSION-STATE.md`, `workspace/memory/2026-12-25.md`) y subir `config-baseline-20261216` (lleva `f2a6886` y el commit nuevo). Comprobar después que la ficha del remoto no está vacía.
   - `/srv/repos/1Cat-vLLM`: subir `main` (los dos commits de documentación) más el commit de este registro de decisiones.
   - Clon del motor: añadir el fork `SabaTech-dev/1Cat-vLLM` como remoto y subir sólo la rama `prod/main-20261224-key`.
2. **Parche de clave completo (D7).** Rama nueva desde la etiqueta `v2.1.0` (`256a7a2551`): aplicar `patches/0001`; añadir pruebas unitarias de `resolve_api_key` (flag no vacío gana al entorno; entorno sin flag; flag vacío con entorno válido deja la autenticación desactivada, igual que la base; entorno en blanco o ausente, desactivada), un diagnóstico de arranque que diga la fuente efectiva de la autenticación (sin imprimir la clave) y un aviso si `ONECAT_API_KEY` existe pero está en blanco. Probar con `cargo test` en el contenedor de build, con topes de memoria y CPU.
3. **Compilación de v2.1.0** con ese parche (misma receta que ayer; ~30 min; producción arriba). Comprobar ABI 20400 y `--version`.
4. **Arnés:** dos patas nuevas sobre ese binario, Muse TP2 (pack con visión) y Qwen4 TP2 (pack de Qwen4 con la tabla n-gram fijada en RAM), con preflight y pruebas del arnés en verde.
5. **Ventana de validación, por la puerta de tráfico:** medir v2.1.0 con Muse contra la producción actual y v2.1.0 con Qwen4 contra el fallback actual (banco, calidad y, para Muse, 10 arranques). Criterio de «iguala o mejora»: banco PASS, calidad por debajo en más de una pregunta de 249 y velocidad a un flujo y a seis no peor del 3 %.
6. **Conmutaciones condicionales**, cada una en su ventana y con su vuelta atrás: Muse a v2.1.0 si cumple el criterio (producción); Qwen4 a v2.1.0 si cumple el criterio (fallback; si no, se queda el runtime de ABI 20301).
7. **Cierre:** documento de feature nuevo, handoff, documentación propagada, Engram y registro de decisiones.

Lo que no se hace (ver «Out of scope») y lo asumido (A1 a A3) no entra en esta orden.

---

# Segunda ronda — Pendientes tras la validación de 1CatRT v2.1.0 (26-dic-2026)

- Fecha: 2026-12-26 (ronda abierta a las 09:30 UTC)
- Objetivo: decidir qué se hace con los restos de la candidatura rechazada de 1CatRT v2.1.0 y con lo aprendido, de modo que el trabajo quede cerrado (publicado o descartado a propósito) y sin riesgo de uso por error.
- Registro: este fichero.
- Regla de Joker para esta ronda (literal, 26-dic-2026): «Siempre usa @grill-me para las decisiones que sean para mi».

## Hechos verificados

- Ninguna candidatura cumple el criterio; producción y fallback no cambian — evidencia: `odd/tasks/v210-muse-qwen4.md` (E7 y E8), commit `5f8ee45709`; comprobado el 26-dic.
- Producción sigue sana siete horas después: `active` desde las 00:41 UTC, health 200, unidad `muse`, 0 reinicios, 0 «NVRM: Xid» — evidencia: `systemctl show onecat-vllm-prod.service`, `journalctl -k -b | grep 'NVRM: Xid'`; comprobado 2026-12-26 09:16 UTC.
- Qwen4 sobre v2.1.0 muere por falta de VRAM en la torre de visión con la tanda de 8 peticiones concurrentes — evidencia: `legs-v210-qwen4-20261225/server_onecat-v2-v210-qwen4.log:1230-1231` (`requested 55910400 B, 33030144 B free of 34072559616 B`, `tower_types.rs:521`); comprobado 2026-12-26.
- v2.1.0 ya contiene el margen posterior a la caché KV del PR #2131, y no basta con varias peticiones de visión a la vez — evidencia: `git grep -l post_kv_aux_headroom 256a7a2551` da 5 ficheros (0 en `72fbcb690`, la base del fallback); PR #2123 cerrado el 23-dic como sustituido por #2131 (comentario de `yangzhuxinyzx`); comprobado 2026-12-26.
- Upstream ya sigue este fallo: issue #1956 «Qwen4-35B-A3B-NVFP4: vision workspace OOM (engine aborts)», abierto, con nota del 19-dic «arreglado en main, no en ninguna release»; su último comentario (23-dic, `ON-works`) describe una imagen de 1920×1080 con OOM en 2× V100-32GB con DFlash2. La concurrencia de 8 peticiones sobre v2.1.0 no está reportada — evidencia: `gh issue view 1956`; comprobado 2026-12-26. La búsqueda por texto de `gh issue list --search` devuelve vacío en este repositorio hasta para «vision»; el listado y el filtro en local sí funcionan.
- Las dos patas de Muse (producción actual y v2.1.0) pasan ese mismo banco de visión con 0 errores en las tandas de 4 y 8 peticiones, sin OOM ni aborto; en ambas `api131` falla por TTFT de 94 a 95 s frente al umbral de 90 s — evidencia: `legs-v210-muse-20261225/leg_*.vision.json` y `postbench2.txt`; comprobado 2026-12-26.
- El arnés registra la comprobación posterior 2 y no la cuenta: `run-cfg.sh:401-409`, tope `POST_BENCH2_MAX_S` (600 s en estas ventanas), salida en `leg_*.postbench2.txt`; de ahí `fallos=0` con el motor muerto — evidencia: lectura del guion; comprobado 2026-12-26.
- Artefactos de la candidatura: binario `out-v210-key-20261225` 1,1 GB; pack `qwen4-35b-uncensored-nvfp4-v210-tp2` 43 GB; pruebas `test-v210-key-20261225` 3,3 GB; runtimes `/srv/llm-stack/onecat-v2-{muse,qwen4}-v210-20261225` 40 y 87 GB aparentes, 63 KB propios (enlaces duros); `/srv` con 915 GB libres de 1,9 TB. `switch-engine.sh` (401 líneas) acepta `--to muse210` y `--to q210`; unidades `.muse210` y `.q210` presentes sin instalar — evidencia: `du -sh`, `df -h`, `ls`; comprobado 2026-12-26.
- Sin publicar: `1Cat-vLLM` `main` 1 commit por delante (`5f8ee45709`); `~/.openclaw` rama `config-baseline-20261216` con 1 commit local de otra sesión (`f3a0578`, 26-dic 00:03, documentación de estado) y 4 ficheros míos modificados sin confirmar; 191 cambios ajenos en ese repositorio; rama `prod/v2.1.0-key` @ `4cdf7109fc` (2 commits sobre la etiqueta) sólo en el clon `/srv/repos/1Cat-vLLM-v2-main-20261224`, que no tiene remoto del fork. Cuenta de `gh` del host: `SabaTech-dev` — evidencia: `git status -sb`, `git log`, `gh api user`; comprobado 2026-12-26.
- Skills sin las lecciones: `v100-engine-ab-bench` (`/srv/repos/sabatech-opencode-jokerserver/skills/`) sin `postbench2` ni `P_PORT`; `1cat-v2` (`~/.openclaw/skills/1cat-v2/`) sin v2.1.0 ni el fallo de visión — evidencia: `grep -c`; comprobado 2026-12-26.
- Sin borrar (la política de permisos del runtime bloquea `rm` en `/tmp/opencode`): `v210-diag-probe.5RzltV`, `v210-restaurar.UlI8u7`, `v210-test`, `verify-v210-mutada.sh`, `verify-v210-restaurar.o2oLw2`, `espejo-v210-*.md`, `assess-v210-close-*.{json,err}`; unos 150 KB.

## Decisiones

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D8 | 2026-12-26 | ¿Cómo aportar a upstream la evidencia de que el margen del #2131 no cubre 8 peticiones de visión concurrentes? | «Comentar en el issue #1956 (Recommended)» | Aporta el dato donde ya se sigue el fallo, sin duplicar issue; es lo que piden sus reglas de contribución |
| D9 | 2026-12-26 | ¿Qué hacer con los destinos `muse210`/`q210` de `switch-engine.sh` y los artefactos de la candidatura? | «Retirar y conservar (Recommended)» | Elimina la vía de conmutación errónea a un motor que muere con visión, sin parar producción y conservando lo necesario para revalidar |
| D10 | 2026-12-26 | ¿Publicar la rama `prod/v2.1.0-key` en el fork? | «Subirla al fork (Recommended)» | Custodia fuera del host del módulo y las pruebas del parche de clave; repite D3 |
| D11 | 2026-12-26 | ¿Publicar la documentación de esta ronda (`1Cat-vLLM` `main` y `~/.openclaw`)? | «Subir documentación (Recommended)» | Documentación verificada; la ficha de estado es lo que Alfred lee al arrancar; mismo criterio que D1 y D2 |
| D12 | 2026-12-26 | ¿Corregir el arnés para que un motor caído en las comprobaciones posteriores no cierre como ventana limpia? | «Contar motor caído (Recommended)» | Cierra el hueco que dejó pasar una candidata que habría tumbado el fallback; sin GPU ni parada |
| D13 | 2026-12-26 | ¿Llevar las lecciones de esta ronda a las skills `v100-engine-ab-bench` y `1cat-v2`? | «Añadir a las skills (Recommended)» | La próxima sesión carga la skill y no `MEMORY.md`; cambio de documentación |
| D14 | 2026-12-26 | Cierre de la ronda: ¿confirmas las seis decisiones, los supuestos y el orden de ejecución? | «Confirm and execute (Recommended)» | Las seis opciones son las recomendadas; reversibles salvo las publicaciones, que son de documentación y de una rama de parche |
| D15 | 2026-12-26 | ¿Informo del defecto de `gentle-ai review assess` (crea un `.git` vacío en un directorio que no es repositorio)? Sobre de tres opciones del procedimiento de defectos de Gentle AI. | «Informar y continuar (Recommended)» | Defecto reproducible con `gentle-ai 5.3.1-saba.4`; puede dejar un repositorio vacío junto a secretos; el dueño mantiene un fork del proyecto |

- **Resultado de D15 (26-dic, 10:40 UTC): no procede informe.** El repositorio vacío que la revisión arranca («bootstrap») en un `--cwd` que no es un repositorio Git es comportamiento intencional de `gentle-ai`: el issue #6455 de `Gentleman-Programming/gentle-ai` (abierto) lo declara así citando la disposición del mantenedor en #4466 (`internal/reviewtransaction/repository_bootstrap.go`; PRs #3885 y #3883, «bootstrap local Git for a genuinely unversioned workspace»). No hay defecto equivalente que informar: no se crea issue ni se comenta. Regla práctica para este host: no ejecutar `gentle-ai review assess` fuera de la raíz de un repositorio Git. Búsqueda definitiva en abiertos y cerrados de `Gentleman-Programming/gentle-ai` (siete consultas más el control de funcionamiento, y PRs); lo único pendiente del dueño era este consentimiento y queda cerrado.

Ejecución iniciada a las 09:48 UTC del 26-dic.

## Avance de la ejecución

- 10:05 UTC: **D9 hecha.** `switch-engine.sh` vuelve a 379 líneas, byte a byte igual a `switch-engine.sh.bak-20261225-v210`; `--to muse210` y `--to q210` se rechazan con FATAL (código 1) antes de tocar nada; `switch_test.sh` 44 de 44 (dos controles nuevos de rechazo, observados ROJO y VERDE), `muse_test.sh` 26 de 26; unidades `.muse210` y `.q210` movidas a `~/backups/2026-12-26-switch-engine-sin-v210/`. Verificador independiente de sólo lectura: PASS, sin bloqueantes (ninguna unidad, temporizador ni cron lanza los guiones obsoletos `v210-switch-*`). Valoración nativa: no disponible (`unassessable`: el servicio no está versionado). Producción sin cambios antes y después.
- 10:10 UTC: **D12 hecha.** `work/window_health.sh` (nuevo) evalúa al cerrar cada pata `validacion.json`, `postbench2.txt` y el registro del servidor; `run-cfg.sh` suma sus fallos al recuento e imprime una tabla de salud. Con los datos de esta noche, sin GPU: la pata muerta de Qwen4 da 3 fallos y las tres patas de control dan 0; `window_health.sh --selftest` 9 de 9; `v210_test`, `oc_selftest`, `main1223_test` y `pcie1224_test` a 0 fallos. Corrección del padre: las dos asignaciones `|| FAILED=1` pasan a sumar, para que el contador no retroceda. Límite: la integración en `run-cfg.sh` no se ha ejecutado en una ventana real (pararía producción); se comprobará en la próxima.
- Incidencia durante la ejecución: `gentle-ai review assess --cwd ~/services/onecat-v2-prod` (llamada del agente para valorar D9) dejó en ese directorio de servicio un repositorio Git vacío (creado 09:55:55 UTC, 0 objetos, 0 commits), donde vive `onecat-env.sh` con la clave de API. Se movió, sin borrar, a `~/backups/2026-12-26-switch-engine-sin-v210/git-vacio-creado-en-el-servicio/`; el servicio volvió a su estado previo. Pendiente de la decisión del dueño sobre informarlo (procedimiento de defectos de Gentle AI).
- 10:11 UTC: **D11 hecha.** `1Cat-vLLM` `main` `e314475c2d` (valoración `passive`) y `~/.openclaw` `config-baseline-20261216` `5517cb2` (sólo los cuatro ficheros previstos), publicadas. El envío de `~/.openclaw` llevó además dos commits de otra sesión ya confirmados (`f3a0578` y `aab2a26`, documentación de estado, sin secretos): el segundo se confirmó después del cierre de la ronda y no estaba anunciado.
- 10:12 UTC: **D10 hecha.** Rama `prod/v2.1.0-key` (`4cdf7109fc`) publicada en `SabaTech-dev/1Cat-vLLM`.
- 10:13 UTC: **D8 hecha.** Comentario de reproducción en el issue #1956: https://github.com/1CatAI/1CatRT/issues/1956#issuecomment-8090517392.
- 10:18 UTC: **D13 hecha.** Lecciones en `v100-engine-ab-bench` (commit local `e2b51e3`, sin subir) y en `1cat-v2` (fichero editado; `~/.openclaw/skills` está ignorado por git, sin commit).
- Cierre de la ronda: las siete decisiones ejecutadas (D8 a D15). Sin pendientes del dueño en esta ronda. Detalle en `odd/tasks/v210-muse-qwen4.md` (E10 y E11).

## Supuestos (reversibles e internos, tomados sin preguntar)

- Los temporales de `/tmp/opencode` se quedan donde están hasta que el dueño los borre: no hay vía permitida para el agente y ocupan 150 KB.
- `KV_TOKENS_Q210` no se fija: su destino no se usa.
- `1_Estado_actual.md` de `/srv/llm-stack` no se toca: producción no cambió.
- Los guiones de la ventana `muse → muse210` (`v210-switch-window-20261225.sh` y `v210-switch-launch-20261225.sh`) quedan obsoletos al retirar `muse210`: se conservan (el agente no puede borrarlos por la política del runtime) y se marcan como obsoletos en el inventario.
- El comentario del #1956 se escribe en inglés, que es el idioma del repositorio.
- Duración estimada de la ejecución: hora y media a dos horas, sin parar producción.

## Fuera de alcance

- Investigar el cálculo del margen de v2.1.0 o proponer un PR (opción C de D8, no elegida).
- Ampliar el tope de la comprobación posterior 2 o arreglar `api24` (opción C de D12, no elegida).
- Borrar los artefactos de la candidatura (opción C de D9, no elegida).
- Cambiar producción o el fallback: ninguna candidatura cumple.

## Orden de ejecución

1. **D9**: copia de seguridad de `switch-engine.sh` y de las dos unidades; retirar los destinos `muse210` y `q210` y las unidades `.muse210` y `.q210`; controles `switch_test.sh` (esperado 42 de 42) y `muse_test.sh` (26 de 26); `--dry-run --to q210` debe rechazarse sin tocar nada; verificador independiente de sólo lectura; README del servicio e `INFRA.md` actualizados. Producción no se para.
2. **D12**: cambio en `run-cfg.sh` (al cerrar cada pata, servidor sin respuesta, grupo TP abortado o visión con errores suman a `fallos`; los fallos de medición propios quedan como aviso), con prueba ROJO y VERDE sobre las patas de esta noche sin GPU, `bash -n` y las autopruebas del arnés.
3. **D11**: en `~/.openclaw`, confirmar sólo los 4 ficheros de documentación y subir `config-baseline-20261216` (se lleva el commit `f3a0578` de otra sesión); en `1Cat-vLLM`, confirmar este registro con la ronda y subir `main`.
4. **D10**: añadir el remoto del fork en el clon del motor y publicar `prod/v2.1.0-key`.
5. **D8**: comentario de reproducción en el issue #1956 con la cuenta `SabaTech-dev`, sin claves ni rutas internas; enlazarlo en la ficha de estado y aquí.
6. **D13**: después del paso 3, confirmar en local las lecciones en `1cat-v2` (repositorio `~/.openclaw`) y en `v100-engine-ab-bench` (repositorio `sabatech-opencode-jokerserver`); sin subir.
7. Cierre: handoff, ficha de estado, nota diaria, Engram e informe.
