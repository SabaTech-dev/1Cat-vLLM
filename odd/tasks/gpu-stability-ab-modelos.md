# GPU stability + A/B de modelos y motor — 19-nov-2026

Objetivo: servir 1Cat-vLLM lo más estable posible perdiendo la menor performance (orden Joker). Branch: n/a (ops de servidor). Test runner: sondas A/B del rig (/srv/benchmarks/lhu/).

## Specs
- S1: Ambas GPUs a 200 W PL y 1500 MHz (config simétrica; revierte el 185 por-GPU del 18-nov).
- S2: O2 en :8009 — MBT 8192→4096 + `--prefill-schedule-interval 2` (el fork ya tiene el flag).
- S3: A/B completo (O6) antes/después de S2 con la sonda del rig: decode t/s single + conc4, y comportamiento de potencia/clocks (muestras >200 W, dips de clock en GPU1).
- S4: A/B de modelo: primero el actual (coder390 NVFP4 W4A16 = mi-qwen38-27b-coldfusion-q4km), luego el candidato https://huggingface.co/Solstice-AI/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NM-DAU-NVFP4 (misma sonda).
- S5: Evaluar https://huggingface.co/0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF/tree/main/GSQ-3bit (compatibilidad vLLM vs llama.cpp; reportar, servir solo si procede).
- S6: Estudiar https://github.com/iamwavecut/ninfer-all — veredicto de adopción (soporte sm70/CUDA 12.x, formatos NInfer, modelos citados por Joker).

## Tasks
- T1 (S1): LHU GPU_PL_GPU1 200 + nvidia-power-limit 200/200 — inline — DONE (pl0=pl1=200, clk 1500; exporter verificado)
- T2 (S2): drop-in :8009 MBT 4096 — DONE (engine confirma max_num_batched_tokens=4096; NOTA: --prefill-schedule-interval NO existe como CLI en este build -> crash-loop 17:45, watchdog restauro ExecStart; pendiente de build 1.5.x)
- T3 (S3): baseline + after probes — DONE (single 44.23->44.36, conc4 145.59->146.45, TTFT 0.231->0.273; potencia equivalente en prompts cortos)
- T4 (S4): Solstice NVFP4 — DONE-veredicto: NO SERVIBLE en este build. Rollback automatico funciono (prod restaurada, health 200). RCA: RuntimeError nvfp4_sm70_prepare: K must be divisible by group size — su empaquetado compressed-tensors NVFP4 (escalas distintas, warning 'global scale for input or weight are different') no cumple la restriccion del kernel SM70 del fork; el coder390 actual (ModelOpt W4A16) si cumple. Via de adopcion: repack al layout ModelOpt o fix del kernel upstream (campana 1.5.x). Nota: v1 del orquestador fallo por systemctl/sin sudo (polkit no interactivo) y midio coder390 — JSON invalidado; v2 con sudo correcto.
- T5 (S5): GGUF GSQ-3bit — DONE-eval: 28.4GB llama.cpp-format; no servible en vLLM TP2; posible via llama-server propio, calidad 3bit inferior al NVFP4 actual
- T6 (S6): ninfer-all — DONE con A/B REAL (19-nov noche, ventana con rollback): docker ghcr cuda12.9 + artefacto nerkyor Coder390 Q4LynnStyle-Q4MTP (19.9GB, mismo tune que prod). RESULTADOS (sonda usage-exacto): ninfer plain 30.9 t/s single / 104 conc4; ninfer MTP3 56.97 single (+28% vs prod 44.44!) / 117 conc4; prod TP2 NVFP4 44.44 / 146.48. TTFT ninfer 0.05s (sin proxy) vs prod 0.23s (via LiteLLM). VEREDICTO: MTP domina single-usuario (+28% en media GPU), prod domina concurrencia (coherente con doc: spec no paga >2 concurrentes en V100). Boot ninfer 60s vs 6.5min vLLM. Fixes de la ventana: bind 127.0.0.1 del contenedor -> --config /models/serve.json (host=0.0.0.0); watchdog se colo en la 2a ventana (parar timer ANTES y verificar); wget -c -O corrompio el artefacto (37GB) -> redescarga con curl -C -. Incidente #719 (auto-round degenerado en SM70) descarta JC1DA; Swift requiere parches HyperQwen.
- T7: docs + cierre — pending

## Log
- L1 (19-nov, Joker, verbatim): "O1 pero Quiero las 2 gráficas a 200w y a 1500mhz, y haz un A/B completo junto con O2 (MBT 4096 + --prefill-schedule-interval 2)... Y O6 hay que hacerlo tambien. En cuanto a modelo a servir prueba el que ya tenemos primero y luego prueba este: [Solstice-AI NVFP4] [0bserverx GGUF GSQ-3bit] y me gustaría que estudiaras este motor de inferencia [ninfer-all] para ver si lo podríamos utilizar y si no beneficiaría, hay modelos como [WaveCut DFlash2-NInfer-v3] [nerkyor NInfer]"
