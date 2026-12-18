# Hardware para entrenar un experto

Receta de BLOQ_v0: ancla Qwen3-8B, tramo de capas 8–28, experto = copia del FFN de esas 20 capas
(3 × 4096 × 12288 × 20 = **3.020 M de parámetros entrenables**), 10 M de tokens únicos × 2 vueltas.

> **Medido** = sale de las fichas de los 11 expertos de BLOQ_v0. **Estimado** = cálculo, sin probar todavía.
> No vendas ni planifiques con una cifra estimada sin medirla antes.

## Lo medido

| | Valor |
|---|---|
| GPU | 1 × H200 (141 GB) |
| Velocidad | 7.939–8.028 tok/s de texto |
| Tiempo de entrenamiento | ~41 min (2.490 s para 20 M de tokens) |
| Coste en vast | ~0,7 GPU-h ≈ 3–4 $ solo el entrenamiento (3,7–5,1 $/GPU-h) |
| Comparación | Una LoRA r128 de ALIA-40b con los mismos datos: 7,1 GPU-h (~10 veces más) |

## Dónde se va la memoria de la GPU (estimado)

| Qué | Receta por defecto | Notas |
|---|---|---|
| Ancla congelada (bf16) | 16 GB | incluye el FFN del ancla, que es el maestro de la KL |
| Experto (pesos maestros fp32) | 12 GB | 6 GB con `--maestros-bf16` |
| Gradientes del experto | 12 GB | 6 GB en bf16 |
| AdamW de 8 bits (bitsandbytes) | 6 GB | 24 GB con AdamW normal (`--sin-opt8`) |
| Activaciones (micro-lote 8 × 1024) | varios GB | casi nada con `--checkpoint` |
| **Total aproximado** | **~46 GB + activaciones** | |

## Qué GPU hace falta (estimado)

| GPU | ¿Vale? | Cómo | Tiempo estimado |
|---|---|---|---|
| H100 / H200 (80–141 GB) | Sí, cómoda | receta por defecto | 40–60 min |
| A100 80 GB | Sí | receta por defecto | ~2 h |
| A6000 / L40S (48 GB) | Ajustada | `--checkpoint --micro 2` | 3–5 h |
| RTX 5090 (32 GB) | Solo con el modo de memoria baja (pendiente) | ver abajo | sin medir |
| RTX 4090 (24 GB) | Solo con el modo de memoria baja y el ancla en 4 bits (pendiente) | ver abajo | sin medir |
| 16 GB | En teoría sí, con todo descargado a la CPU | muy lento; no recomendado | — |

**Cuidado con `--maestros-bf16`.** Con lr 5e-5, una actualización suele ser menor que la precisión de bf16 en esos pesos y se redondea a cero. Sin redondeo estocástico o suma compensada (Kahan), el experto aprende menos. Usa esta opción solo para probar, no para un experto de verdad.

## Modo de memoria baja (pendiente de implementar y medir)

| Truco | Ahorro | Coste |
|---|---|---|
| Recomputar activaciones (`--checkpoint`, ya está) | las activaciones | ~30 % más lento |
| Paso del optimizador capa a capa dentro del backward | los 12 GB de gradientes completos | ninguno en la receta |
| Estado del optimizador en la RAM de la CPU (tipo ZeRO-Offload) | 6 GB | unos segundos por paso (+30–40 min en total) |
| Experto en bf16 con redondeo estocástico | 6 GB | riesgo pequeño de calidad |
| Ancla en 4 bits (nf4) | ~11 GB | el maestro de la KL deja de ser exactamente el ancla de la inferencia; hay que validarlo |

| Objetivo | Combinación | Memoria estimada |
|---|---|---|
| 32 GB | ancla bf16 exacta + checkpointing + paso en el backward + optimizador en CPU | ~25 GB |
| 24 GB | lo anterior + ancla en 4 bits | ~14–18 GB |

Antes de usar un experto entrenado así, compáralo con uno de la receta por defecto en la misma área
(mismas preguntas de validación). Solo si no pierde, se da el modo por bueno.

**Lo que no sirve para ahorrar memoria**
- Sustituir el experto por una LoRA: en la fase 0 se midió que apenas se quedaba con el conocimiento.
- Usar un ancla más pequeña: es otro producto.

## Pasos previos al entrenamiento (también usan GPU)

| Etapa | Qué carga | Tiempo estimado (H200) |
|---|---|---|
| `preguntas` | redactor Qwen2.5-7B (vLLM), ~9.500 pasajes | 10–20 min |
| `general` | el ancla (vLLM), ~1.200 respuestas | < 5 min |

Sin vLLM funcionan con transformers, varias veces más lentos.

## Resto del equipo

| | Valor |
|---|---|
| Disco | ~50 GB (ancla 16 GB + redactor 15 GB + experto 6 GB + datos + caché) |
| RAM | 32 GB (64 GB con el optimizador en la CPU) |
| Software | Python ≥ 3.10; PyTorch 2.x con CUDA; transformers 5; safetensors; bitsandbytes (AdamW de 8 bits); vLLM opcional |

## Por qué importa

Un experto entrenado en una sola estación de trabajo con una GPU **dentro del hospital** permite que los datos no salgan nunca.
Fuera viaja solo el archivo del experto (6 GB) y su `experto.json`. Ver el apartado de privacidad del README.

## Inferencia del modelo montado (estimado, BLOQ_v0 con 11 expertos)

| | Valor |
|---|---|
| Pesos totales | ~41,4 B de parámetros (~83 GB en bf16) |
| Dónde cabe | 1 × H200 o 2 × 80 GB con `device_map="auto"` |
| Activos por token | ~14,2 B: el ancla más 2 expertos (3 FFN en el tramo) |
| Enrutador | una pasada del prompt por cada experto antes de generar (11 pasadas de prefill) |
