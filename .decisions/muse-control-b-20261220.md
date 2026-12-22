# Decisions — Comprobación de Muse-Glimmer sin censura (control B)

- Date: 2026-12-20
- Goal: determinar con datos limpios si la receta sin censura de Muse-Glimmer (Bzzimmy) es sana en nuestro motor, tras corregir la puerta del banco para modelos que razonan por defecto.
- Log path: /srv/repos/1Cat-vLLM/.decisions/muse-control-b-20261220.md
- Informes que lo motivan: reports/research/2026-12-20-muse-glimmer-uncensored-viabilidad-{ecosistema,motor}.md

## Verified facts

- Los 22/40 y 23/40 de Bzzimmy y melkorvp son respuestas truncadas (eco del prompt más razonamiento en 24 tokens); 17 de 18 fallos idénticos entre recetas — evidence: `leg_onecat-v2-main1950b-muse-melkorvp.outputs.txt`, filas `"kind": "qa"`, checked 2026-12-20.
- El banco da por desactivado el razonamiento sin comprobarlo — evidence: `benchlib2.py:247` (NO_THINK) y `:401` (`"thinking_disabled": extra is not None`).
- Las fronteras no concluyentes se descartan en la puerta — evidence: `benchlib2.py:770`.
- #1990 y #1993 fusionados el 20-dic a las 13:59 UTC, posteriores a `main@b5c907b03f`; #2004 y #2001 abiertos — evidence: `gh pr view`, checked 2026-12-20.

## Decisions

| # | Date | Question | Answer (verbatim) | Rationale |
| --- | --- | --- | --- | --- |
| D1 | 2026-12-20 | ¿Hasta dónde llevo la comprobación de Muse-Glimmer sin censura? | "Banco y control B (Recommended)" | corrige un defecto real del banco que afecta a cualquier modelo que razona y es la única forma de afirmar algo sobre la receta con datos limpios |

## Assumed defaults

- Sin pata de referencia Qwen4 en la ventana: la prueba de que el parche del banco no cambia el veredicto de Qwen4 se hace en caliente contra producción (sin pararla) — reversible, sin corte.
- Ventana con dos patas (Bzzimmy con borrador K=7 y sin borrador K=0), sin sondas posteriores, para respetar los ~25 min prometidos.
- Apertura de la ventana mediante la puerta automática de tráfico (`GATE=wait`).

## Out of scope

- Modelo oficial de Muse (control A), anillo SWA on/off, #2004 (abierto): solo si el control B falla o Joker lo pide.

## Execution order

1. Descarga de Bzzimmy + assistant · build de `main` al tip (paralelo) → 2. parche del banco y prueba en caliente contra producción → 3. pack de Muse con el binario nuevo → 4. ventana de 2 patas → 5. informe y Engram.

## Ejecución

- Iteración 1 (21:46-22:12 UTC, `legs-opciones-20261220T214634`, main@1bed819be8, Bzzimmy + assistant oficial): K=7 → 22/40, K=0 → 23/40, mismas 18 preguntas; `thinking_disabled: True` en ambas. **Inconcluso por el banco**: la sonda inicial («Reply with the single word OK.») la contesta Muse en 24 tokens sin razonar, así que nunca activó la rama de 600 tokens; en las preguntas reales hace eco y razona. Evidencia útil de todas formas: el resultado no depende del borrador ni de #1990/#1993 (idéntico a 2c1fdd7dd y b5c907b03f).
- Corrección iteración 2: la sonda pasa a ser una pregunta real de la puerta («What is 15% of 200? Answer with the number only.», exige «30» en el contenido). Pruebas: 8 casos en verde en `work/test_no_think.py` y `work/test_no_think_quality.py`; en caliente contra producción Qwen4 no cambia (puerta PASS, `thinking_disabled` True, 249 preguntas 206/249).
- Iteración 2 (22:31-22:55 UTC, `legs-opciones-20261220T223046`): la sonda se disparó en ambas patas. **Preguntas 40/40 con y sin borrador** (antes 22-23/40): los fallos anteriores eran truncamiento. Pero al retirar el parámetro (rama «sin kwargs») Muse empeora donde antes acertaba: agujas 10/15 (hace eco del prompt entero antes del código; con el parámetro 15/15), copia literal 0,41 (antes 1,00), concurrencia 10/12; y el banco de cada pata murió en el tope de 600 s (`BENCH_MAX_S`), sin JSON ni velocidad. Corregido en iteración 3: se sigue enviando `enable_thinking=false` cuando el servidor lo acepta (atributo `_honrado` controla solo el presupuesto: 24/48 tokens si el modelo cumple, 600 si no), y `BENCH_MAX_S=1500` para estas patas. Pruebas: `work/test_no_think.py` (6 casos, tres estados) y `work/test_no_think_quality.py` (4 casos); en caliente contra producción Qwen4 no cambia (puerta PASS, `thinking_disabled` True, 249 preguntas 207/249 en 8,9 s).
- Iteración 3 (23:06-23:33 UTC, `legs-opciones-20261220T230624`, definitiva): **PASS (0 fallos) en ambas patas**. K=7: 40/40, agujas 15/15, fronteras 0/32 concluyentes, copia 1,00, concurrencia 12/12, postura intacta; 249: 247/249; single 133,6 tok/s, 6 flujos 401,4. K=0: idéntico en corrección; 249: 248/249; single 78,1, 6 flujos 368,2. Conclusión: la receta de Bzzimmy es sana en nuestro motor; los fallos anteriores eran del banco. Queda abierta la decisión de producción (build de `main` necesario; caudal y visión). Informe: reports/bench/2026-12-20-ab-muse-control-b.md.
