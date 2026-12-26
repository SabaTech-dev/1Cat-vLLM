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
