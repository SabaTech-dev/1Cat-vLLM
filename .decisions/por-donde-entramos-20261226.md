# Decisiones — Por dónde entramos tras el barrado del 26-dic-2026 (1CatRT y V100)

- Date: 2026-12-26
- Goal: elegir el orden de ataque de lo que dejó el barrado y la validación de v2.1.0, empezando por lo que más riesgo quita o más desbloquea por euro de ventana.
- Log path: este fichero (`/srv/repos/1Cat-vLLM/.decisions/por-donde-entramos-20261226.md`).
- Regla de Joker (literal, 26-dic-2026): «Siempre usa @grill-me para las decisiones que sean para mi».

## Verified facts

- Estado de upstream a las 17:05 UTC: `main` de 1CatRT sigue en `dda0dd0ef4` (0 commits nuevos desde el corte del barrado, 11:35 UTC), sin tags nuevos — evidencia: `git fetch upstream` y `git rev-list --count dda0dd0ef4..upstream/main`; comprobado 2026-12-26.
- El autor del #1956 (`dralkaar`, con un despliegue en 2× V100 de 32 GB en TP2 sobre v2.1.0) verificó nuestra reproducción en el código de la etiqueta y respondió a las 11:31 y 11:56 UTC: `tower_types.rs:521` es `ensure_buf`, una zona de trabajo de sólo crecimiento sin guarda presupuestaria; el búfer de embeddings de visión escala con la suma de todos los elementos de visión del paso; la reserva `VISION_WORKSPACE_HEADROOM_BYTES = 384 MiB` es fija por motor «by design» y no escala con la concurrencia; no hay ajuste en el servidor (constante de compilación) y lo que existe es `max_pixels` por petición, bajar `--gpu-memory-util` en el arranque o `ONECAT_VISION=0`; ambas constantes siguen igual en `main` — evidencia: comentarios del #1956 leídos con `gh api` el 2026-12-26.
- En v2.1.0 el tope por imagen es de 4.096 tokens fusionados (4,19 MP) desde el PR #2108; una sola imagen al tope exige alrededor de 1,2 GiB de zona de trabajo (cálculo del autor sobre su coste medido de unos 300 KB por token) — evidencia: mismo comentario; es su medición, no la nuestra.
- En su despliegue la VRAM libre cayó de unos 487 MiB a 83 MiB tras horas de tráfico de sólo texto y una sola imagen de 1,76 MP abortó el motor (`requested 16035840 B, 15728640 B free`) — evidencia: comentario de las 11:56 UTC.
- Nuestra producción (Muse sobre `f5c922555d`, 16 h 24 min sirviendo, 43.230 peticiones con estado 200 desde las 00:41 UTC) tiene **5.274 MiB de VRAM libre por GPU**; en la ventana del 25-dic el banco de visión tomó 27.769 MiB como base (unos 5.000 MiB libres): no hay decaimiento — evidencia: `nvidia-smi --query-gpu=memory.free` a las 17:05 UTC y `baseline_mib` de `legs-v210-muse-20261225/leg_onecat-v2-main1224-muse-vision.vision.json`; comprobado 2026-12-26.
- El código de visión de producción es el mismo que el de v2.1.0 (`vision_bridge.rs` y `tower_types.rs` sin diferencias entre `f5c922555d` y `256a7a2551`) — evidencia: `git diff --stat`; comprobado 2026-12-26.
- Tráfico de visión en producción desde las 00:41 UTC: una mención de imagen en el diario — evidencia: `journalctl -u onecat-vllm-prod.service`; comprobado 2026-12-26. El límite de 8 imágenes por prompt documentado (`MM_IMAGES`) no aparece en la unidad `.muse` ni en `serve-prod.sh` de la V2: no está comprobado que exista en la V2.
- El PR #2236 se cerró sin fusionar porque su autor comprobó en `main@dda0dd0ef4` que #2239 ya resuelve el caso (bloques utilizables de 17.668 a 38.047 en su escenario) — evidencia: último comentario del #2236; comprobado 2026-12-26.
- Sin publicar: `1Cat-vLLM` `main`, 1 commit por delante; `~/.openclaw`, 2 ficheros modificados sin confirmar; repositorio común de skills, 1 commit local y 1 cambio sin confirmar; documentos de campaña (`feat/ab-decisivo-rag-calidad`), commits de hoy sin subir; todos con remoto `origin` — evidencia: `git status -sb` y `git remote`; comprobado 2026-12-26.

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-26 | ¿Cuál es el primer frente técnico que abrimos? | «el punto 1 y punto 2» | Respuesta libre del dueño: el diagnóstico de Qwen4 con margen y la compilación de `main` con el A/B de Muse; no el arnés |
| D2 | 2026-12-26 | ¿Cuándo cerramos el riesgo residual de producción con prompts de muchas imágenes grandes? | «Anotarlo y arreglarlo en ventana (Recommended)» | No hay exposición hoy; tocar producción sólo merece la pena junto con otro cambio |
| D3 | 2026-12-26 | ¿Leemos ahora el hilo enlazado «Uplift for everyone on 1cat without 4x nvlink» con el navegador del dueño? | «Leerlo ahora (Recommended)» | Puede traer ajustes aplicables a TP2 por PCIe; el coste es una página |
| D4 | 2026-12-26 | ¿Publicamos lo que ha quedado en local? | «Publicar todo (Recommended)» | Documentación y skills que sólo existen en este host |
| D5 | 2026-12-26 | (Depende de D1) ¿Cómo se combinan el diagnóstico de Qwen4 y el A/B de Muse? | «Una ventana combinada (Recommended)» | Evita medir Qwen4 dos veces y hace un único corte por la puerta de tráfico; el dato de Qwen4 corresponde a la versión que llevaría el fallback |

## Assumed defaults

Reversibles e internos; tomados sin preguntar. Se vuelven a listar al cierre.

- Los temporales de `/tmp/opencode` se quedan: el agente no puede borrarlos (política del runtime).
- El comentario de respuesta al #1956 con el resultado del diagnóstico se redactará en inglés y con barrido de privacidad, como el anterior.

## Out of scope

- Cambiar el motor o el modelo de producción sin ventana ni validación.
- Parchear el motor para reservar margen de visión: upstream tiene el hueco abierto (#1956); aquí sólo se prueban palancas de configuración.
- Vigilar a diario los 40 repositorios del megahilo que no encajan con dos V100.

## Execution order

| D6 | 2026-12-27 | Cierre de la ronda: ¿confirmas las cinco decisiones, los supuestos y el orden de ejecución? | «Confirm and execute (Recommended)» | Las cinco decisiones están tomadas y el plan no conmuta nada por sí solo |

Ejecución iniciada a las 00:05 UTC del 27-dic-2026.

## Execution order

1. **D4, publicar**, con barrido de secretos antes de cada envío: `~/.openclaw` (2 ficheros sin confirmar), `1Cat-vLLM` `main` (este registro), repositorio común de skills (commit local de la lección del arnés y cambio sin confirmar de `upstream-sweep`), documentos de campaña (rama `feat/ab-decisivo-rag-calidad`).
2. **D3**: leer el hilo «Uplift for everyone on 1cat without 4x nvlink» con el navegador del dueño (una pestaña, sólo lectura) y resumirlo en el documento canónico y en el informe del research.
3. **D2**: anotar el riesgo de producción (prompts con muchas imágenes al tope) en la ficha de estado y en el handoff, como pendiente de la próxima ventana de producción.
4. **D1 y D5, preparación de la ventana combinada** (delegada en un worker acotado): rama `prod/main-20261226-key` desde `dda0dd0ef4` con los dos commits del parche de clave (`33d5ed3be1` y `4cdf710`); compilación en el contenedor de build (misma ABI 20400: se reutilizan los packs de Muse y de Qwen4); runtimes con enlaces duros; perfiles del arnés `onecat-v2-main1226-muse-vision` y `onecat-v2-main1226-qwen4` (éste con `--gpu-memory-util` bajado para dejar unos 1,5 GiB libres por GPU); banco de visión ampliado con una imagen al tope (4,19 MP); lanzador de una ventana de tres patas (producción actual con Muse, Muse sobre `main`, Qwen4 sobre `main`); autopruebas del arnés y ensayo del lanzador.
5. **Abrir la ventana** por la puerta de tráfico (`GATE=wait`); producción parada unas 2 horas y devuelta activa siempre.
6. **Evaluar**: criterio de siempre (banco PASS, calidad como máximo una pregunta por debajo de 249, velocidad a un flujo y a seis no peor del 3 %) y, para Qwen4, si pasa la visión con margen. Sin conmutar nada: requiere nueva decisión del dueño.
7. **Cierre**: documentación, memoria e informe. El comentario con el resultado en el #1956 sólo se publica con consentimiento del dueño.
