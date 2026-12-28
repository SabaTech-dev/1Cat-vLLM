# Decisiones — Cierre de pendientes y limpieza tras la campaña de 1CatRT (28-dic-2026)

- Date: 2026-12-28
- Goal: cerrar lo pendiente de la campaña (riesgo de imágenes, ramas locales, documentos de campaña) y dejar el host limpio de candidatos descartados, conservando la evidencia.
- Log path: este fichero (`/srv/repos/1Cat-vLLM/.decisions/limpieza-y-pendientes-20261228.md`).
- Regla de Joker (literal, 26-dic-2026): «Siempre usa @grill-me para las decisiones que sean para mi». Orden (literal, 28-dic-2026): «termina lo pendiente y haz limpieza».
- Protocolo de limpieza: skill `cleanup-audit` (rescate previo, clasificación, propuesta por olas, ejecución sólo con aprobación del dueño).

## Verified facts

- Espacio antes de limpiar: `/srv` 916 GB libres de 1,9 TB (49 % usado), `/home` 128 GB libres, `/tmp` 27 GB libres — evidencia: `df -h`; medido 2026-12-28. No hay presión de disco.
- De unos 151 GB de ficheros únicos del conjunto «candidato», sólo **60,5 GB viven por completo dentro de él** (≈46 GB del pack `qwen4-35b-uncensored-nvfp4-main1227-tp2` y ≈14,5 GB de compilaciones y pruebas); los otros ≈90 GB están enlazados con producción o el fallback y no se liberan al borrar candidatos — evidencia: inventario por inodo del agente de sólo lectura (28-dic-2026).
- Temporales y pruebas sin valor: ≈6,6 GB (`/tmp/opencode/d-main1227-XUPcKm` 3,3 GB, `build-v2/test-v210-key-20261225` 3,3 GB, y unas decenas de carpetas menores) — evidencia: mismo inventario.
- Evidencia a conservar: ≈10,7 MB (`build-v2/logs-20261220/`, `ab/cfg/legs-*`, `ab/cfg/run-opciones-2026122[5678]T*.log`) — evidencia: mismo inventario.
- No son candidatos descartados: `out-main1224-20261224` y `out-mainkey-20261224` (builds de producción), `out-maintip-20261221` (reconstruido el 23-dic para perfiles de Muse), `out-apifix-*` (el perfil `onecat-v2-v210-w2fix` usa `out-apifix-w2fix-20261220` como referencia del fallback) — evidencia: `ab/profiles.sh` y nota E5 de `odd/tasks/v210-muse-qwen4.md`; clasificado por el padre.
- El arnés referencia los builds y runtimes candidatos desde los perfiles `onecat-v2-v210-*`, `onecat-v2-main1226-*` y `onecat-v2-main1227-*`, sus pruebas (`v210_test.sh`, `v210_gmu_test.sh`, `main1226_test.sh`, `main1227_test.sh`) y sus lanzadores — evidencia: `ab/profiles.sh`, `ab/work/`, `build-v2/v-*`; el 23-dic borrar un build dejó dos perfiles sin binario (lección de `cleanup-audit`).
- Motor de producción (`f5c922555d`): sin tope al número de imágenes por petición ni `max_pixels` de servidor; para Muse-Glimmer el `max_pixels` por petición se ignora y la zona de visión se dimensiona por la imagen máxima del paso; cada imagen se topa a 4.096 tokens fusionados; palanca `ONECAT_GLIMMER_MAX_IMAGE_TOKENS` (defecto 4096, de 16 a 16384), que hoy el servicio no pasa; `--max-body-mb` (256 MiB en `serve-prod.sh`) topa el cuerpo de la petición — evidencia: `crates/onecat-serve/src/vision_input.rs:39-54`, `crates/onecat-models/src/muse_glimmer/vision.rs:23,64-70,110-128`, `crates/onecat-vision/src/muse_glimmer_layout.rs:15-28`, `serve-prod.sh:54,92-94,122-125` (agente de sólo lectura, 28-dic-2026).
- Fallback (`72fbcb690`): sin tope de imágenes ni `check_vit_item`; `preprocessor_config.json` de su `model-root` fija el tamaño por defecto (`longest_edge: 16777216`, acotado a 1,31 Mpx) sólo si el cliente no envía `max_pixels` (puede pedir hasta 16,77 Mpx); únicas palancas CLI: `--max-body-mb`, `--max-queue-depth`, `--max-concurrency` — evidencia: `vision_expand.rs:118`, `preprocess.rs:366-390`, `load.rs:28,546-567` y `/srv/llm-stack/onecat-v2-apifix-w2fix-20261220/model-root/preprocessor_config.json:2-4`.
- La V1 sí limitaba (`MM_IMAGES=8`, `MM_MAX_PIXELS=2097152`); en la V2 no existen — evidencia: `/home/joker/services/onecat-vllm-prod/serve-prod.sh:54-55,112-113`.
- LiteLLM: sin límites por modelo de cuerpo, imágenes o píxeles en `config.yaml`; no comprobado si la versión 1.113.5 ofrece un middleware de tamaño — evidencia: `~/services/litellm/config.yaml`, `NOTES.md:19`.
- En local, sin publicar: ramas `prod/main-20261226-key` (`f1df4e6e2f`) y `prod/main-20261227-key` (`dfb1308247`) en el clon del motor; commit `976c0af1f5` del registro de decisiones en `1Cat-vLLM` `main`; documentos de campaña en `feat/ab-decisivo-rag-calidad`, que GitHub rechaza por dos packs de más de 100 MB en su historial (`research/repomix/motores-alt/PolyStrata-remote-20261125.md` 113,5 MB y `Strata-remote-20261125.md` 122,0 MB) — evidencia: `git status -sb`, salida del `git push` rechazado.
- El runtime de OpenCode bloqueó `rm` al agente el 26-dic («Blocked by configuration policy») — evidencia: llamada bloqueada en esa sesión.

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-28 | ¿Qué olas de limpieza se aprueban? | «Olas 1 y 2 (Recommended)» | Cada cosa borrada tiene receta documentada y la evidencia se queda entera |
| D2 | 2026-12-28 | ¿Cómo se acota el riesgo de imágenes en producción y en el fallback? | «Producción intacta; red en fallback (Recommended)» | El riesgo real está en el fallback y la red no cuesta ningún reinicio de producción |
| D3 | 2026-12-28 | ¿Qué se hace con las ramas locales del motor y el último commit del registro? | «Publicar ramas y registro (Recommended)» | Misma operación que la ya autorizada para `prod/v2.1.0-key`; evita que las mediciones sólo se reproduzcan desde este host |
| D4 | 2026-12-28 | ¿Qué se hace con los documentos de campaña que GitHub rechaza? | «Rama limpia sin packs y publicar (Recommended)» | Publica los documentos sin perder nada irrepetible |
| D5 | 2026-12-28 | Cierre de la ronda: ¿confirmas las cuatro decisiones, los supuestos y el orden de ejecución? | «Confirm and execute (Recommended)» | Las cuatro decisiones están tomadas y producción no se para en ningún paso |

Ejecución iniciada a las 01:10 UTC del 28-dic-2026.

## Avance de la ejecución

- **D2, hecha (01:20 UTC).** Unidad del fallback `~/services/onecat-v2-prod/onecat-vllm-prod.service.v2`: línea `Environment=MAX_BODY_MB=32` (copia previa `.bak-20261228-body`). `serve-prod.sh:54` lee `MAX_BODY_MB` del entorno y `:123` lo pasa como `--max-body-mb`; comprobado en modo seco: 32 con la variable, 256 sin ella. Unidad válida según `systemd-analyze verify` (con nombre de unidad válido, porque systemd rechaza el sufijo `.v2`); `switch_test.sh` 44 de 44 y `muse_test.sh` 26 de 26. Producción intacta: unidad `.muse` y unidad instalada sin cambios, `active`, health 200. El fallback tomará el tope la próxima vez que se arranque; peticiones de más de 32 MB recibirán error 413 en lugar de tumbar el motor.
- **D3, en parte (01:25 UTC).** Ramas `prod/main-20261226-key` (`f1df4e6e2f`) y `prod/main-20261227-key` (`dfb1308247`) publicadas en el fork `SabaTech-dev/1Cat-vLLM`, sha verificados en GitHub. Pendiente: confirmar y subir los registros a `1Cat-vLLM` `main` al cierre.
- **D1, hecha.** Rescate copiado a `/srv/build-1cat/build-v2/logs-20261220/candidatos-descartados-20261228/` (128 KiB: seis `ORIGEN.txt` de runtimes, metadatos de los tres packs, `huellas.txt` con 18 sha256, `recetas.md` e `inventario-tamanyos.txt`). Retirada del arnés, movida a `~/backups/2026-12-28-candidatos-descartados/` (240 KiB): 17 guiones y copias de `build-v2/`, 8 de `ab/work/` y los ocho bloques de perfil de `ab/profiles.sh` (copia previa `profiles.sh.bak-20261228-limpieza`; `onecat-v2-v210-w2fix` conservado); prueba nueva `ab/work/ventana_test.sh`. Borradas 66 rutas: ola 1, 53 entradas de `/tmp/opencode` y `test-v210-key-20261225`; ola 2, `out-{v210-key-20261225,main1226-key-20261226,main1227-key-20261227}`, los seis runtimes candidatos y los tres packs candidatos. Espacio: `/srv` de 916 a 966 GB libres (≈49 GiB) y `/tmp` ≈3,3 GiB. Incidencia: el `model-root` de `onecat-v2-qwen4-v210-20261225` era de sólo lectura; se dio permiso de escritura sólo a los directorios de esa ruta (ficheros de pesos compartidos intactos) para poder borrarla. El runtime no bloqueó el borrado. Auditoría: `/srv/llm-models/ninfer-coder390/CLEANUP_AUDIT_20261228.md` (commit `eaeb167`). Comprobado por el padre a las 08:40 UTC: producción `active`, health 200, unidad `muse`, 0 reinicios; todo lo conservado existe; 0 restos de lo borrado; `ventana_test.sh` 0 fallos.
- **D4, hecha.** Rama `docs/campana-1cat-sin-packs` publicada en `SabaTech-dev/ninfer-coder390` (sha `653543cf`, 196 commits reescritos sin `research/repomix`, ningún fichero por encima de 50 MB, `fsck` sin errores; https://github.com/SabaTech-dev/ninfer-coder390/tree/docs/campana-1cat-sin-packs). Respaldo de la original en local: `backup/feat-ab-decisivo-rag-calidad-20261228` (`c2832af`). `git filter-repo` está instalado pero roto en este host; se usó `git filter-branch` en un clon temporal (`/tmp/opencode/docs-limpio-20261228`, 35 MB) sin tocar el árbol original.
- **D3, completa.** Registros de decisiones subidos a `1Cat-vLLM` `main` (sha en el informe final).

## Assumed defaults

Reversibles e internos; tomados sin preguntar.

- Los builds de producción, el reconstruido del 21-dic, los `out-apifix-*`, los runtimes y packs de producción y del fallback, y toda la evidencia de las ventanas se conservan.
- Antes de borrar un candidato se rescatan `ORIGEN.txt`, `pack_meta.json` y las huellas al directorio de evidencia de la campaña.
- Lo que se retira del arnés se retira completo (perfil, prueba y lanzador que lo señalan), dejando los resultados y registros.

## Out of scope

- Tocar producción, el fallback o sus unidades sin una ventana y la skill `cambiar-produccion-llm`.
- Reescribir el historial de repositorios publicados.

## Execution order

Orden ejecutado tal como se confirmó: (1) limpieza, (2) red en el fallback, (3) ramas y registros publicados, (4) rama limpia de documentos publicada, (5) cierre. Ronda cerrada a las 08:45 UTC del 28-dic-2026. Producción no se paró ni se reinició en ningún paso.
