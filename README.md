# BLOQ

BLOQ es un modelo de lenguaje hecho por piezas:

- **el ancla**: un modelo base congelado, ahora Qwen3-8B;
- **los expertos**: copias del FFN de un tramo de capas del ancla. Cada experto se afina con los textos de **un** dominio;
- **un enrutador**: decide, para cada petición, qué expertos usar y con qué peso.

Cada experto se entrena por separado: en otro momento, en otra máquina, incluso en otra institución. Después se juntan sin reentrenar nada. Se pueden añadir expertos al modelo y se pueden quitar.

**BLOQ_v0** es el primer modelo de prueba:

- 11 expertos de áreas médicas;
- tramo de capas 8–27 de Qwen3-8B;
- 41,4 B de parámetros guardados, de los que ~14 B están activos con 2 expertos.

Se carga y se ejecuta como cualquier modelo de `transformers`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("ruta/a/BLOQ_v0", trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained("ruta/a/BLOQ_v0", trust_remote_code=True, dtype="bfloat16", device_map="auto")
x = tok.apply_chat_template([{"role": "user", "content": "¿Qué fármacos prolongan el QT?"}], add_generation_prompt=True,
                            enable_thinking=False, return_tensors="pt", return_dict=True).to(m.device)
y = m.generate(**x, max_new_tokens=300)
print(tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
print(m.bloq_ultimo["pesos"])           # qué expertos eligió el enrutador y con qué peso
```

Hace falta `trust_remote_code=True`: el código del modelo (`configuration_bloq.py`, `modeling_bloq.py`) va dentro de la carpeta del modelo. Sin esa opción, la carga falla porque `model_type` es `bloq`. El modelo funciona con `generate`, con caché, con lotes con relleno a la izquierda y con `device_map="auto"`.

| Método | Qué hace |
|---|---|
| `m.bloq_enrutar()` | el enrutador, como viene calibrado (lo normal) |
| `m.bloq_ancla()` | solo el ancla: el Qwen3-8B original, sin tocar |
| `m.bloq_fijar({"farmacologia": 0.75})` | pesos fijados a mano (un dict, o un tensor `[N]` o `[B, N]`) |
| `m.bloq_ultimo` | la evidencia y los pesos de la última petición |

## Cómo funciona

En cada capa del tramo, el FFN se sustituye por una mezcla, calculada en fp32:

```
y = ancla(x) + w · Σᵢ pᵢ · (expertoᵢ(x) − ancla(x))
```

El enrutador por **evidencia** decide los pesos en tres pasos:

1. Antes de generar, mide con cada experto, de uno en uno, el log p medio del mensaje del usuario. Para eso hace N pasadas del prompt, una por experto.
2. Reparte con `softmax(evidencia / τ)`.
3. Se queda con los `k` mejores, renormaliza y multiplica por `w`.

Los pesos se fijan una vez por secuencia, con el prompt. Al generar ya no cambian.

Los parámetros del enrutador (`τ`, `k`, `w`) se calibran con preguntas de validación de la tarea (ver `calibrar.py`) y quedan en `config.json`. En BLOQ_v0, los de partida son τ = 0,0949, k = 2 y w = 0,75.

## Los tres pasos: experto → calibrar → empaquetar

### 1. Entrenar un experto: `entrenar_experto.py`

```bash
python entrenar_experto.py todo --salida trabajo/cardio --nombre cardiorrespiratorio \
    --descripcion "cardiology, pulmonology, intensive care" \
    --corpus datos/cardio/*.jsonl.gz --ajeno datos/digestivo/*.jsonl.gz \
    --descontaminar tareas/*.jsonl
```

Hay cuatro etapas: `datos`, `preguntas`, `general` y `entrenar`. Se pueden lanzar por separado, y `todo` las encadena. Si una etapa ya está hecha, se salta. Si el entrenamiento se corta, se reanuda desde `estado.pt`.

La receta por defecto es la de los 11 expertos de BLOQ_v0:

- 10 M tokens únicos de texto del dominio, leídos 2 veces;
- preguntas con respuesta literal, sacadas del propio texto por un redactor (Qwen2.5-7B);
- KL al ancla en tres tipos de prompt: los propios, los de otro dominio y los generales;
- programa WSD con lr 5e-5 y AdamW de 8 bits.

`python entrenar_experto.py --help` da todos los parámetros.

El resultado queda en `trabajo/cardio/experto/`:

| Archivo | Contenido |
|---|---|
| `pesos.safetensors` | gate/up/down de cada capa del tramo, ~6 GB en bf16 |
| `experto.json` | los metadatos, formato `bloq-experto-1` |

`experto.json` recoge:

- nombre, descripción, ancla y tramo;
- el sha256 de los pesos;
- la receta, los datos (con sus huellas) y el coste medido (GPU, segundos, tok/s).

Los expertos son intercambiables siempre que compartan el mismo ancla y el mismo tramo.

**Hardware.** Con una H200 el experto tarda ~41 min (medido). Para saber qué GPU sirve y qué falta para GPUs de 24–32 GB, ver [docs/hardware.md](docs/hardware.md).

### 2. Calibrar: `calibrar.py`

```bash
python calibrar.py --expertos trabajo/*/experto --validacion tareas/validacion.jsonl \
    --test tareas/test.jsonl --salida trabajo/calibracion
```

Recibe los expertos que le des y elige, en las preguntas de validación:

- `k`: cuántos expertos activar;
- `w`: cuánto pesan;
- `τ`: lo afilado que es el reparto.

Cómo elige:

- **τ**: si las preguntas traen `duenos` (qué expertos deberían responderlas), se ajusta a ellos. Si no, se parte del valor por defecto.
- **La rejilla `k × w × τ`**: se mide entera y gana el mayor acierto.
- **Empates**: gana la `k` más pequeña y, después, la `w` más cercana a 0,75.

El resultado se guarda en `calibracion.json`, con:

- el elegido;
- la rejilla entera;
- el ancla y el oráculo (el mejor experto pregunta a pregunta, como techo);
- la diferencia con el ancla con su IC 95 % por bootstrap;
- el acierto por grupo;
- si das `--test`, el acierto en test sin reajustar nada.

Las tareas se pasan en jsonl, una pregunta tipo test por línea:

```json
{"id": "x1", "pregunta": "…", "opciones": ["…", "…", "…", "…"], "respuesta": 2, "idioma": "es", "duenos": ["farmacologia"], "grupo": "val|farmacologia|es"}
```

En vez de `pregunta` y `opciones` puede venir `entrada`, con el texto ya formateado. `contexto` es opcional y sirve para preguntas con texto de apoyo (RAG). `duenos` y `grupo` también son opcionales.

### 3. Empaquetar: `empaquetar.py`

```bash
python empaquetar.py --expertos trabajo/*/experto --calibracion trabajo/calibracion/calibracion.json \
    --salida modelos/BLOQ_v0 --nombre BLOQ_v0 --comprobar-sha
```

Escribe una carpeta de modelo de Hugging Face completa:

| Archivo | Contenido |
|---|---|
| `config.json` | con `auto_map` y el enrutador calibrado |
| `model-*.safetensors` + índice | el ancla y los expertos, en fragmentos |
| tokenizador | con el relleno a la izquierda |
| `configuration_bloq.py`, `modeling_bloq.py` | el código del modelo |
| `expertos/*.json` | la ficha de cada experto |
| `bloq.json` | parámetros, enrutador, expertos y calibración |
| `README.md` | la ficha del modelo |

La carpeta se puede subir tal cual al Hub, o copiarla a otra máquina.

### Evaluar: `evaluar.py`

```bash
python evaluar.py --modelo modelos/BLOQ_v0 --tarea tareas/test.jsonl --salida eval/bloq.json
python evaluar.py --modelo modelos/BLOQ_v0 --tarea tareas/test.jsonl --salida eval/ancla.json --modo ancla
```

Puntúa cada pregunta tipo test por el log p de la letra de cada opción.

Da el acierto:

- en total;
- por idioma, por tipo y por área;
- con qué letra contesta más;
- con qué frecuencia elige primero al experto "dueño" del tema.

Otras opciones:

- `--parte k/n` reparte las preguntas entre varias GPU y `--juntar` une las partes;
- `--adaptador` pone una LoRA (peft) encima, para comparar con otros modelos;
- sirve también para cualquier modelo causal que no sea BLOQ.

## Lo que podemos decir (y lo que todavía no)

Este es el primer intento. Las cifras de BLOQ_v0 las da su ficha (`README.md` del modelo empaquetado), con IC 95 %.

**Medido** (fase 1, 18-12-2026). Preguntas tipo test de 11 áreas médicas, sacadas de literatura abierta, en español e inglés. Las cifras son de acierto (%) con IC 95 %.

| Comparación | Resultado |
|---|---|
| Expertos + enrutador frente al ancla Qwen3-8B (todas las áreas) | 64,2 frente a 62,3: **+2,0 [+1,2, +2,7]** |
| Frente a ALIA-40b sin afinar (todas las áreas) | 64,2 frente a 59,3: **+4,9** (~2,9 los pone Qwen y ~2,0 los expertos) |
| Misma base y mismos textos: 11 expertos frente a una LoRA de Qwen3-8B | expertos +2,0 con 7,6 GPU-h; LoRA −0,0 con 26,5 GPU-h |
| Mismos textos de un área (ciencias básicas, 872 preguntas): Qwen + experto frente a ALIA-40b + LoRA (con KL) | **+3,9 [0,0, +7,9]** |
| Lo que gana el experto menos lo que gana la LoRA de ALIA, en esa área | +2,2 [−1,0, +5,7]; **en español el experto gana +5,5 [+2,5, +8,8]** y la LoRA +0,9 |
| Coste de entrenar esa área con los mismos ~20 M de tokens | **experto 0,70 GPU-h frente a LoRA de ALIA-40b 7,10 GPU-h (~10 veces menos)** |

Qué permite vender esto:

- **Coste: sí.** Con el mismo texto, un experto cuesta ~10 veces menos que una LoRA sobre un modelo de 40B y rinde igual o algo más. Hay que decir "en nuestra implementación": parte de la diferencia viene de cómo está programado cada entrenamiento.
- **Rendimiento: "ligeramente mejor", con matices.** Frente al 40B sin afinar, la ventaja es clara (+4,9). Frente al 40B afinado con los mismos textos, solo se midió un área: +3,9 [0,0, +7,9], justo en el límite. La ventaja del experto se ve con claridad **en español**.
- **Comparación pendiente.** La LoRA de ALIA-40b de las 11 áreas se entrenó sin KL y salió rota (53,8 %). No sirve para comparar.

**No es todavía una victoria general.** La mejora es pequeña y se ha medido en preguntas sintéticas generadas por un LLM. Faltan:

- benchmarks externos más amplios;
- evaluación humana;
- un 40B afinado (con KL) en todas las áreas;
- comparar con más rivales.

**Protección de datos: qué es defendible y qué no.**

Defendible hoy:

- **Los datos de un dominio viven en un experto concreto e identificable.** Si hay que retirar unos datos (derecho al olvido, fin de un convenio), se quita ese experto y el modelo sigue funcionando sin reentrenar nada.
- **Cada experto se puede entrenar dentro de la institución dueña de los datos.** Solo sale la pieza: un archivo de pesos con su ficha.
- **El ancla no se toca.** Todo lo aprendido está en los expertos, y se puede auditar experto a experto.

**No medido todavía: que un experto "memorice menos".** Un FFN afinado *puede* memorizar texto literal. Antes de afirmarlo hay que medirlo con dos pruebas:

- **canarios**: frases únicas insertadas en el corpus, para ver si el modelo las reproduce;
- **ataque de pertenencia** (membership inference): ver si se puede saber qué textos estaban en el entrenamiento.

Las dos se comparan con una LoRA del modelo grande entrenada con los mismos datos. Hasta tener esa medida, no lo pongas en material de venta.

**Límites conocidos de BLOQ_v0**

- La receta de los expertos entrena respuestas de una frase, así que el modelo tiende a contestar corto. En las preguntas abiertas del área medida cubre menos puntos clave que el ancla: 17,9 % frente a 19,6 %.
- El enrutador elige primero al experto "dueño" del tema solo en una parte de las preguntas (está en `bloq.json`).
- Coste del enrutador: con 11 expertos, son 11 pasadas del prompt antes de la primera palabra. Generar no cuesta más que con el ancla con 2 FFN extra.
- No es un producto sanitario ni sustituye el juicio clínico.

## Requisitos

- Python ≥ 3.10;
- PyTorch 2.x;
- `transformers` ≥ 5 (probado con 5.27);
- `safetensors` y `numpy`.

Para entrenar hace falta además:

- `bitsandbytes`, para AdamW de 8 bits;
- `vllm` (opcional), para que el redactor y las respuestas generales vayan más rápido.

`peft` solo hace falta para `evaluar.py --adaptador`. Ver [requirements.txt](requirements.txt).

Para cargar BLOQ_v0 en bf16 hacen falta ~83 GB de memoria de GPU: una H100/H200, o varias GPU con `device_map="auto"`.

## Estructura

```
bloqs/configuration_bloq.py   BloqConfig (Qwen3Config + tramo, expertos y enrutador)
bloqs/modeling_bloq.py        BloqForCausalLM: la mezcla por capa y el enrutador dentro de forward
bloqs/comun.py                lectura de expertos y tareas, plantillas, puntuación tipo test, carga
entrenar_experto.py           un experto: datos, preguntas, prompts generales y entrenamiento
calibrar.py                   k, w y τ del enrutador para una tarea
empaquetar.py                 la carpeta del modelo, lista para transformers
evaluar.py                    acierto en tareas tipo test (BLOQ, solo ancla o cualquier modelo)
docs/hardware.md              qué GPU hace falta para entrenar un experto (medido y estimado)
```
