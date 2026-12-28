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
| D7 | 2026-12-27 | Tras la ventana combinada, ¿qué hacemos con el fallback de Qwen4? (Medir v2.1.0 con margen / adoptar main con margen / dejarlo) | «Revisa primero las issues y si hay novedades de actualición en upsdtream de 1catrt y vemos que probamos.» | Respuesta libre del dueño: barrido incremental de 1CatRT antes de decidir qué probar |
| D8 | 2026-12-27 | ¿Publicamos en el #1956 los datos de la ventana (la palanca de `--gpu-memory-util` y la velocidad de `main` con Qwen4)? | «Informar en el #1956 (Recommended)» | Son los datos que faltan en el hilo y el autor espera exactamente ese dato |
| D9 | 2026-12-27 | (Tras el barrido incremental) ¿Qué probamos en la próxima ventana? | «Main nueva, cuatro patas (Recommended)» | Única opción que responde a la vez sobre Muse y sobre Qwen4 con el código que llevaría producción, con el arreglo de visión (#2283) dentro |
| D10 | 2026-12-27 | Cierre de la ronda: ¿confirmas la decisión D9, los supuestos y el orden? | «Confirm and execute (Recommended)» | La decisión está tomada y el plan no conmuta nada por sí solo |
| D11 | 2026-12-28 | Tras la ventana de cuatro patas, ¿qué hacemos con el fallback de Qwen4? | «Medir v2.1.0 con margen (Recommended)» | Única combinación que reúne el build más rápido medido con Qwen4 (336,6 tok/s a un flujo) con la palanca que ya funciona; cuesta 30 minutos |
| D12 | 2026-12-28 | ¿Publicamos en upstream la verificación del arreglo (#2283) y la regresión de velocidad de `main` nueva? | «Informar: arreglo y regresión (Recommended)» | Datos que el mantenedor no tiene; la regresión afecta a cualquier host con PCIe |
| D13 | 2026-12-27 | Cierre de la ronda: ¿confirmas las decisiones D11 y D12, los supuestos y el orden? | «Confirm and execute (Recommended)» | Ambas decisiones están tomadas y nada se conmuta por sí solo |
| D14 | 2026-12-28 | ¿Qué fallback de Qwen4 dejamos tras las cinco ventanas? | «Dejarlo y acotar el riesgo (Recommended)» | Ninguna candidata cumple el criterio de velocidad a un flujo; el riesgo se cierra con configuración en la próxima ventana de producción |

D12 ejecutada a las 23:17 UTC del 27-dic: issue nuevo **#2351** con la regresión de velocidad de `main@f026ae7546` (https://github.com/1CatAI/1CatRT/issues/2351; sin duplicados previos entre las issues abiertas desde el 20-dic) y comentario de verificación del arreglo en el PR #2283 (https://github.com/1CatAI/1CatRT/pull/2283#issuecomment-8132976628), ambos en inglés, con barrido de privacidad a cero y sin atribuir la causa. D11 en curso: preparación de la ventana de una pata (v2.1.0 con `--gpu-memory-util 0.85`).

## Resultado de la ventana de una pata: v2.1.0 con `--gpu-memory-util 0.85` (27-dic, 23:33 a 23:53 UTC)

Ventana `legs-v210-gmu-window-20261228` (20 minutos, puerta despejada a los 10 minutos). Producción devuelta activa, health 200, unidad `muse`, 0 reinicios, HBM 1053 MHz. Corrección del padre antes de abrirla: el lanzador fijaba `BANK_LOW=0` (sin el pase de calidad con razonamiento bajo); se cambió a `BANK_LOW="${BANK_LOW:-0}"` y se relanzó con `BANK_LOW=1` (copia `v-v210-gmu-window-launch-20261228.sh.bak-20261228-banklow`).

| Pata | Un flujo | Seis flujos | Mín./flujo | Mixto | 24k decode | Calidad sin razonar / con low | Visión 4 y 8 | Imagen al tope ×4 | Caché KV | VRAM usada |
|---|---|---|---|---|---|---|---|---|---|---|
| v2.1.0 (`256a7a2551`) + clave, `0.85` | **200,4 (−34,0 %)** | **411,6 (−26,1 %)** | 57,1 | 273,5 | 218,1 | 208 / 241 | 0 errores | OK, 0,24 s | 1.610.816 | 30.041 MiB |

Frente a v2.1.0 con el ajuste por defecto (336,6 y 626,0): −40,5 % a un flujo. **NO cumple**: la palanca resuelve la visión en v2.1.0, pero a ese precio. La hipótesis de D11 (que mantendría la velocidad) queda desmentida. Control de salud: OK, 0 fallos, 2 avisos.

**Cuadro final del fallback de Qwen4** (un flujo / seis flujos; visión): fallback actual 303,4 / 557,2, pasa con margen justo; v2.1.0 por defecto 336,6 / 626,0, muere; v2.1.0 con 0,85 200,4 / 411,6, pasa; `main@dda0dd0ef4` con 0,85 285,3 / 582,5, pasa; `main@f026ae7546` por defecto 269,5 / 589,0, pasa; `main@f026ae7546` con 0,85 273,5 / 602,2, pasa. Ninguna versión con visión robusta iguala al fallback actual a un flujo; la más cercana es `main@dda0dd0ef4` con la palanca (−6,0 %).

Ejecución de D9 y D10 iniciada a las 19:50 UTC del 27-dic (preparación delegada; la ventana la abre el padre).

## Resultado de la ventana de cuatro patas (27-dic, 21:45 a 23:07 UTC)

Ventana `legs-main1227-window-20261227` (unidad `v-main1227-window-20261227`, abierta por la puerta de tráfico a las 21:45:28 UTC tras 7 minutos de espera, 82 minutos). Producción devuelta activa, health 200, unidad `muse`, 0 reinicios, HBM 1053 MHz. Binario de `prod/main-20261227-key` @ `dfb1308247` (`main@f026ae7546` + parche de clave; `onecat d48d6f30cdb6c0b8`, biblioteca `b25be48c2164c893`, ABI 20401; packs reempaquetados). Cuarta pata en el puerto 8083 porque el 8081 lo ocupa `searxng`.

| Pata | Un flujo | Seis flujos | Mixto | Calidad (sin razonar / low) | Visión 4 y 8 peticiones | Imagen al tope (4 concurrentes) | Caché KV (tokens) |
|---|---|---|---|---|---|---|---|
| Producción actual (Muse sobre `f5c922555d`) | 142,0 | 453,1 | 135,3 | 247 / 247 | 0 errores | OK, 1,02 s | 2.456.720 |
| Muse sobre `main` nueva | **123,6 (−13,0 %)** | 436,0 (−3,8 %) | 135,1 | 246 / 246 | 0 errores | OK, 1,02 s | 2.985.856 |
| Qwen4 sobre `main` nueva, ajuste por defecto | 269,5 | 589,0 | 273,8 | 209 / 241 | 0 errores | OK, 0,34 s | 1.329.456 |
| Qwen4 sobre `main` nueva, `--gpu-memory-util 0.85` | 273,5 | 602,2 | 269,6 | 207 / 242 | 0 errores | OK, 0,23 s | 1.265.088 |

- **Muse sobre `main` nueva: NO cumple**, y peor que la `main` de ayer (139,1 → 123,6 a un flujo: −11,1 % adicional entre `dda0dd0ef4` y `f026ae7546`). Producción se queda en `f5c922555d`. Candidatos sin aislar: #2287 y #2304 (transporte unificado NVLink más PCIe), #2283 (puerta de la captura perezosa de grafos), #2282.
- **Qwen4 sobre `main` nueva: la visión queda cerrada sin palanca** (arreglo #2283 verificado en este host: unos 4 GiB libres por GPU con el ajuste por defecto). El ajuste `0.85` ya casi no cambia la caché y no explica la lentitud (273,5 frente a 269,5, dentro del ruido). Velocidad: −11,2 % a un flujo frente al fallback actual (303,4), −5,5 % frente a la `main` de ayer (285,3); +5,7 % y +8,1 % a seis flujos; mixto −21 %; calidad 241 y 242 de 249.
- **Control de salud de ventana (D12) verificado en vivo**: las cuatro patas marcan OK con 0 fallos sumados y 3, 3, 2 y 2 avisos (`api24` sin PID del motor; `api131` en Muse por TTFT de 95 a 96 s sobre el umbral de 90 s, y en la referencia «la respuesta no repite el código escondido» con `finish_reason length`).
- `fallos=0` al cerrar la ventana.

D8 ejecutada a las 19:35 UTC del 27-dic: comentario publicado en el #1956 con la cuenta `SabaTech-dev` (https://github.com/1CatAI/1CatRT/issues/1956#issuecomment-8128728463), barrido de privacidad a cero y sin respuestas nuevas previas en el hilo. D7 en curso: barrido incremental de 1CatRT desde el 26-dic 11:35 UTC, en un agente de sólo lectura; después se presenta al dueño qué probar.

## Barrido incremental de 1CatRT (27-dic, 11:35 UTC del 26-dic a 19:38 UTC; comprobado por el padre)

- `main` en `f026ae7546` (27-dic 14:10 UTC), 19 commits desde `dda0dd0ef4`, 15 PRs fusionados; sin tags nuevos (v2.1.0 sigue siendo la última release). **ABI 20401** (`csrc/core/include/onecat/types.h`): los packs existentes son ABI 20400 y hay que reempaquetarlos para este código.
- **#1956 cerrado el 27-dic a las 04:16 UTC por `yangzhuxinyzx`** como resuelto, por el PR #2283 (`ddb3438b1a`): `VISION_WORKSPACE_HEADROOM_BYTES` pasa de 384 a 768 MiB, puerta de la captura perezosa de grafos para que no se coma la reserva de visión, liberación de búferes y guardas SM70 (#2243). Nuestro comentario de las 19:35 quedó en el hilo ya cerrado.
- **Transporte unificado NVLink y PCIe**: #2287 (fase 1, 10:02 UTC: PCIe P2P y host-mapped unificados, «elimina el acantilado PCIe en prefill y decode») y #2304 (fase 2, 10:27 UTC: comunicación asíncrona con el motor de copias, prefill en dos partes y KeepDequant, «0 B de VRAM extra»). RELEVANTE para TP2 por PCIe.
- Muse-Glimmer: #2244 fusionado (03:31 UTC: llamadas a herramientas con `response_format` JSON); #2217 (tokens de control leídos del tokenizer). Abiertos, sin fusionar ni revisar: #2294 (escala del selector DFlash2, «hasta 18 % más rápido»), #2341 (reutiliza logits del grafo), #2204 (prefill en dos partes, medido en 4× V100 con NVLink).
- Qwen4 abiertos, sin fusionar: #2342, #2343, #2338, #2336, #2324, #2307, #2333 (rendimiento de prompt y MoE en Volta), #2329 (grafos para 28 a 56 flujos).
- Candidatos para la lentitud de `main` con Qwen4 a un flujo, sin aislar: #2239 (presupuesto de VRAM), #2255 (optimización SM70 de Qwen3.8 con kerneles compartidos), #2200 y #2180 (MoE), `2b80896f40` (cabeza de lenguaje polimórfica), #2223 y #2206.
- Nuestros frentes sin respuesta: #1938, #1940, #1899.

Ejecución iniciada a las 00:05 UTC del 27-dic-2026.

## Execution order

1. **D4, publicar**, con barrido de secretos antes de cada envío: `~/.openclaw` (2 ficheros sin confirmar), `1Cat-vLLM` `main` (este registro), repositorio común de skills (commit local de la lección del arnés y cambio sin confirmar de `upstream-sweep`), documentos de campaña (rama `feat/ab-decisivo-rag-calidad`).
2. **D3**: leer el hilo «Uplift for everyone on 1cat without 4x nvlink» con el navegador del dueño (una pestaña, sólo lectura) y resumirlo en el documento canónico y en el informe del research.
3. **D2**: anotar el riesgo de producción (prompts con muchas imágenes al tope) en la ficha de estado y en el handoff, como pendiente de la próxima ventana de producción.
4. **D1 y D5, preparación de la ventana combinada** (delegada en un worker acotado): rama `prod/main-20261226-key` desde `dda0dd0ef4` con los dos commits del parche de clave (`33d5ed3be1` y `4cdf710`); compilación en el contenedor de build (misma ABI 20400: se reutilizan los packs de Muse y de Qwen4); runtimes con enlaces duros; perfiles del arnés `onecat-v2-main1226-muse-vision` y `onecat-v2-main1226-qwen4` (éste con `--gpu-memory-util` bajado para dejar unos 1,5 GiB libres por GPU); banco de visión ampliado con una imagen al tope (4,19 MP); lanzador de una ventana de tres patas (producción actual con Muse, Muse sobre `main`, Qwen4 sobre `main`); autopruebas del arnés y ensayo del lanzador.
5. **Abrir la ventana** por la puerta de tráfico (`GATE=wait`); producción parada unas 2 horas y devuelta activa siempre.
6. **Evaluar**: criterio de siempre (banco PASS, calidad como máximo una pregunta por debajo de 249, velocidad a un flujo y a seis no peor del 3 %) y, para Qwen4, si pasa la visión con margen. Sin conmutar nada: requiere nueva decisión del dueño.
7. **Cierre**: documentación, memoria e informe. El comentario con el resultado en el #1956 sólo se publica con consentimiento del dueño.

## Resultado de la ventana combinada (27-dic, 01:49 a 02:55 UTC)

Ventana `legs-main1226-window-20261227` (unidad `v-main1226-window-20261227`, abierta por la puerta de tráfico a las 01:49:52 UTC, 66 minutos). Producción devuelta activa, health 200, unidad `muse`, 0 reinicios. Binario de `prod/main-20261226-key` @ `f1df4e6e2f` (`onecat 63eaec69d8e0727b`, biblioteca `e571f88761031563`, ABI 20400).

| Pata | Un flujo | Seis flujos | Mixto | Calidad (sin razonar / low) | Visión 4 y 8 peticiones | Imagen al tope (4,19 MP) |
|---|---|---|---|---|---|---|
| Producción actual (Muse sobre `f5c922555d`) | 143,8 | 457,1 | 135,3 | 247 / 248 de 249 | 0 errores | OK (4 concurrentes, 1,06 s) |
| Muse sobre `main` + clave | 139,1 (**−3,3 %**) | 460,1 (+0,7 %) | 133,2 (−1,5 %) | 247 / 247 | 0 errores | OK (0,88 s) |
| Qwen4 sobre `main` + clave, `--gpu-memory-util 0.85` | 285,3 | 582,5 | 272,6 | 210 / 241 | 0 errores | OK (sola 2,30 s; 4 concurrentes 0,29 s) |

- **Muse sobre `main`: NO cumple** el criterio (velocidad a un flujo por debajo del 3 %). Patrón repetido: v2.1.0 perdió un 4,4 % y `main` un 3,3 %. Producción se queda como está.
- **Qwen4 con margen: la palanca funciona.** Con `--gpu-memory-util 0.85` el motor arrancó con 1.259.376 tokens de caché KV y unos 5,3 GiB libres por GPU (27.205 MiB usados de 32.768), y pasó la tanda de 8 peticiones de visión y la sonda de imagen al tope, sin OOM ni abortos.
- **Qwen4 sobre `main` es más lenta que el fallback actual**: 285,3 frente a 303,4 tok/s a un flujo (−6,0 %); a seis flujos 582,5 frente a 557,2 (+4,5 %); mixto 272,6 frente a 345,0 (−21 %); calidad 241 de 249 frente a 242 y 243. Y más lenta que v2.1.0 sin margen: 336,6 → 285,3 a un flujo y 626,0 → 582,5 a seis.
- **Falso positivo del control de salud (D12) en vivo**: las tres patas marcaron «+1 fallo, 0 avisos» por «evaluación de salud ilegible; cuento 1 fallo» (rama fail-closed de `check_leg_health`); reevaluada a mano, la pata de producción da 0 fallos y 3 avisos. Las pruebas de D12 se hicieron en frío y no cubrieron el instante del cierre. **Causa exacta (corregida el 27-dic)**: `work/window_health.sh` no tenía permiso de ejecución (0644) y `run-cfg.sh` lo invocaba directamente («Permiso denegado», líneas 83-84, 165-166 y 246-247 del registro del arnés); las pruebas lo llamaban con `bash` y no detectaban el bit. Arreglo: permiso 0775, invocación con `bash`, espera acotada de hasta 10 s a la línea final de parada del registro del servidor, una única línea final `FALLOS=` siempre, ficheros ausentes como aviso (salvo el registro del servidor, que es fallo); `--selftest` 13 de 13 y 4 fixtures nuevos en `main1226_test.sh`; reevaluadas las patas: las tres de esta ventana 0 fallos, la muerta del 25-dic 3 fallos. Comprobado por el padre.
- **Reinicio del host a las 03:48:58 UTC del 27-dic** (53 minutos después de cerrarse la ventana; no lo hizo el agente; causa no investigada). Producción vuelta por el arranque automático a las 03:50: activa, health 200, unidad `muse`, 0 reinicios, vigilantes y LiteLLM activos (comprobado a las 19:26 UTC).

## Cierre de la ronda (28-dic, 00:10 UTC)

Producción (`f5c922555d` + parche de clave, Muse-Glimmer TP2) y el fallback (Qwen4 TP2 «fix W2») **sin cambios**, por decisión D14. Resumen de todo lo medido:

| Build y ajuste | Un flujo | Seis flujos | Tráfico mixto | Calidad con razonamiento bajo (de 249) | Visión (4 y 8 peticiones; imagen al tope ×4) | Caché KV | VRAM libre aprox. |
|---|---|---|---|---|---|---|---|
| **Fallback actual**: `72fbcb690` + parches, por defecto | **303,4** | 557,2 | **345,0** | 242-243 | pasa el banco; sin tope por imagen | 1.404.688 | 500 MB |
| v2.1.0 (`256a7a2551`) + clave, por defecto | **336,6** (+11 %) | **626,0** (+12 %) | 276,9 | 241 | **el motor muere** (`tower_types.rs:521`, 33 MB libres) | 1.902.544 | 33 MB |
| v2.1.0 + clave, `--gpu-memory-util 0.85` | 200,4 (−34 %) | 411,6 (−26 %) | 273,5 | 241 | pasa; OK, 0,24 s | 1.610.816 | 2,6 GiB |
| `main@dda0dd0ef4` + clave, `0.85` | 285,3 (−6 %) | 582,5 (+4,5 %) | 272,6 | 241 | pasa; OK, 0,29 s | 1.259.376 | 5,3 GiB |
| `main@f026ae7546` + clave, por defecto | 269,5 (−11 %) | 589,0 (+5,7 %) | 273,8 | 241 | pasa; OK, 0,34 s | 1.329.456 | 4 GiB |
| `main@f026ae7546` + clave, `0.85` | 273,5 (−10 %) | 602,2 (+8,1 %) | 269,6 | 242 | pasa; OK, 0,23 s | 1.265.088 | 5,6 GiB |

Porcentajes contra el fallback actual. Con Muse-Glimmer 1.5 30B: producción (`f5c922555d`) 142,0 a 146,5 tok/s a un flujo; v2.1.0 −4,4 %; `main@dda0dd0ef4` −3,3 %; `main@f026ae7546` −13,0 %.

Pendiente para la próxima ventana de producción (D2 y D14): comprobar el límite de imágenes por petición de la V2 y si el motor admite un `max_pixels` por defecto; fijar ambos para producción y para el fallback. En upstream: issue #2351 (regresión de decode a un flujo) y comentario en el PR #2283, sin respuesta. En local, sin publicar: ramas `prod/main-20261226-key` y `prod/main-20261227-key`, binarios `out-main1226-key-20261226` y `out-main1227-key-20261227`, runtimes y packs de ambas.
