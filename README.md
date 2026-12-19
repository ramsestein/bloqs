<p align="center"><img src="docs/img/cabecera.svg" alt="Proyecto BLOQs: modelos de IA a medida, montados con piezas compartidas" width="100%"></p>

> El **Proyecto BLOQs** describe la implementación de una nueva arquitectura de montaje, entrenamiento e inferencia de modelos de lenguaje grandes especializados en tareas, priorizando la seguridad, la trazabilidad de la información, la posibilidad de compartir conocimiento y facilitando la actualización de los mismo.
>
> **BLOQs** permite enseñar a un modelo de lenguaje médico lo que sabe un servicio, un hospital o una fuente, **sin que sus textos salgan de donde están**. Cada uno entrena un **bloque** pequeño con sus textos; los bloques se montan, como piezas, sobre un modelo común abierto.
>
> Este repositorio es el código de **BLOQ_v0**, el primer modelo montado así, y las herramientas para hacer, calibrar y empaquetar bloques.
>
> El modelo **BLOQ_v0** se ha entrenado enteramente con datos públicos que se pueden auditar en las fichas de los expertos, ningún dato propio o del Hospital Clinic de Barcelona se ha utilizado en la construcción de esta prueba de concepto.

## Descargas

| Qué | Contenido | Enlace |
|---|---|---|
| **Modelo BLOQ_v0** | La carpeta lista para usar con `transformers`: pesos (16 fragmentos, ~78 GB), código del modelo, tokenizador, ficha y `resultados/` | https://drive.google.com/drive/folders/1siRowdE6ls2UN5RnvPVMaAOqYGpHda_i?usp=sharing |
| **Bloques de área** | Los 11 bloques sueltos, cada uno con `pesos.safetensors` (6 GB) y su ficha `experto.json`, para montar otros modelos con `calibrar.py` y `empaquetar.py` | https://drive.google.com/drive/folders/1p9SGa6rpOg5vvVHT7duQ2_4wfnhUfcyp?usp=sharing |

## De dónde viene y qué aporta

**BLOQ_v0 es una prueba de concepto.** Es la primera versión: sirve para comprobar que la idea funciona, no para cerrar el diseño. Casi todas sus piezas tienen precedentes. Lo que BLOQ propone es una forma concreta de combinarlas para que el conocimiento de cada dominio se pueda entrenar, gobernar y retirar por separado.

### Antecedentes

**Mezcla de expertos.** Un modelo con varias subredes («expertos») y un enrutador que decide cuáles usar para cada token. Es una forma de tener muchos parámetros y activar solo unos pocos ([Shazeer et al., 2017](https://arxiv.org/abs/1701.06538); [Fedus et al., 2021](https://arxiv.org/abs/2101.03961)). Los expertos y el enrutador se entrenan juntos, en el mismo preentrenamiento. Ningún experto corresponde a un dominio concreto ni se puede añadir o quitar por separado.

**El conocimiento vive en las FFN.** Las capas FFN de un transformer funcionan como memorias de clave y valor ([Geva et al., 2020](https://arxiv.org/abs/2012.14913)). Los hechos concretos se pueden localizar y editar en las FFN de las capas intermedias ([Meng et al., 2022](https://arxiv.org/abs/2202.05262)). Por eso los bloques de BLOQ son FFN, y solo de un tramo de capas.

**Expertos por dominio.**
- [DEMix](https://arxiv.org/abs/2108.05036) (Gururangan et al., 2021) pone un FFN por dominio. Al inferir, mezcla los expertos según una posterior sobre los dominios, calculada con lo bien que cada experto predice el contexto. Es el antecedente más directo del enrutador por evidencia.
- [Branch-Train-Merge](https://arxiv.org/abs/2208.03306) (Li et al., 2022) entrena en paralelo modelos completos, uno por dominio, a partir de una semilla común, y los combina con esa misma posterior. [c-BTM](https://arxiv.org/abs/2303.14177) (Gururangan et al., 2023) cambia los dominios etiquetados por agrupaciones automáticas.
- [Branch-Train-MiX](https://arxiv.org/abs/2403.07816) (BTX; Sukhbaatar et al., 2024) entrena copias por dominio de un modelo preentrenado. Luego junta sus FFN como expertos de una mezcla de expertos, promedia el resto de los pesos y **afina el conjunto**, enrutador incluido, con los datos de todos los dominios.

**Fusión de pesos.** En lugar de enrutar, se suman las diferencias de pesos de varios modelos afinados desde la misma base:
- [task arithmetic](https://arxiv.org/abs/2212.04089) (Ilharco et al., 2022);
- [TIES](https://arxiv.org/abs/2306.01708) (Yadav et al., 2023) y [DARE](https://arxiv.org/abs/2311.03099) (Yu et al., 2023), que reducen las interferencias entre ellas.

El resultado es un solo modelo estático, igual para todas las preguntas.

**Bibliotecas de adaptadores.** [LoRA](https://arxiv.org/abs/2106.09685) (Hu et al., 2021) abarató afinar. Trabajos posteriores enrutan sin entrenamiento conjunto entre adaptadores hechos por separado: [Arrow](https://arxiv.org/abs/2405.11157) (Ostapenko et al., 2024) y [PHATGOOSE](https://arxiv.org/abs/2402.05859) (Muqeeth et al., 2024). [Yadav et al. (2024)](https://arxiv.org/abs/2408.07057) revisan esta línea de «reciclar y enrutar» expertos.

**Medicina en español.** [HEAD-QA](https://arxiv.org/abs/1906.04701) (Vilares y Gómez-Rodríguez, 2019) recoge preguntas de exámenes sanitarios reales de España, y es la prueba externa que usamos en español. La alternativa habitual para el español es un modelo grande preentrenado con mucho texto en español, como ALIA-40b.

### Qué aporta BLOQ: dónde se diferencia

Ningún elemento por separado es nuevo. Hasta donde sabemos, ningún trabajo anterior los junta para lo que se busca aquí: que **el que tiene los textos haga su pieza, y la pieza se pueda montar, auditar y retirar sin tocar las demás**.

1. **Bloques independientes de verdad.** Cada bloque se entrena solo, sobre un ancla pública congelada, en el equipo de quien tiene los textos, y sujeto al ancla por una KL. Después no hay ninguna fase común:
   - DEMix entrena los expertos juntos;
   - BTM parte de una semilla común entrenada para eso;
   - BTX afina el conjunto con los datos de todos.

   En BLOQ, nadie necesita juntar los textos de todos los dominios en un mismo sitio.
2. **Un enrutador sin pesos entrenables.** La evidencia es el log p del mensaje bajo cada bloque, como la posterior de DEMix y BTM. Aquí se aplica a FFN de un modelo preentrenado y se ajusta solo con tres números (k, w, τ) sobre una validación. Añadir el bloque número 12 obliga a recalibrar, no a reentrenar. Además, se puede leer qué bloque contestó cada pregunta y por qué.
3. **Mezcla acotada alrededor de un ancla que no se toca.** La fórmula es `y = ancla + w · Σ pᵢ (bloqueᵢ − ancla)`, con w < 1. El modelo nunca se aleja del ancla más de lo que permite w, y con w = 0 es exactamente el ancla. En las mezclas de expertos no hay ancla, y la fusión de pesos la cambia de forma permanente. En BLOQ_v0 esto se traduce en que **no empeora en ninguno de los seis benchmarks**.
4. **La atención es la misma para todos.** Solo cambian las FFN de las capas 8–27, y la atención es siempre la del ancla. Así los bloques de distintos dueños encajan sin promediar pesos, que BTX sí necesita.
5. **La pieza viene con su ficha.** `experto.json` dice con qué textos (y sus huellas), con qué receta y con qué coste se hizo cada bloque. Lo que se gobierna (un servicio, una fuente, un convenio) es también lo que se monta y se retira.

## Las piezas

<p align="center"><img src="docs/img/piezas.svg" alt="Ancla, bloque de área, enrutador y bloque de tarea" width="100%"></p>

| Pieza | Qué es | Quién la hace | Con qué |
|---|---|---|---|
| **Ancla** | Un modelo abierto, igual para todos y congelado: hoy Qwen3-8B. Pone el idioma y el conocimiento general. | Nadie: es común | No se entrena |
| **Bloque de área** | Una copia del FFN de las capas 8–27 del ancla, afinada con los textos de **un** dominio (~3.000 M de parámetros, ~6 GB). | Cada hospital o persona, en su equipo | Texto sin etiquetar del área |
| **Enrutador** | Decide, para cada petición, qué bloques usar y con qué peso. | Se calibra por tarea | Preguntas de validación |
| **Bloque de tarea** | Un adaptador que enseña un trabajo («informe → JSON»). *Todavía no está en BLOQ_v0.* | Cualquiera | Ejemplos de entrada y salida |

En el código, un bloque de área se llama **experto**: `entrenar_experto.py`, `--expertos`, `experto.json`.

**BLOQ_v0** junta el ancla, **11 bloques de áreas médicas** y el enrutador: 41,4 B de parámetros guardados, ~14 B activos con 2 bloques. Se carga y se ejecuta como cualquier modelo de `transformers`.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("ruta/a/BLOQ_v0", trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained("ruta/a/BLOQ_v0", trust_remote_code=True, dtype="bfloat16", device_map="auto")
x = tok.apply_chat_template([{"role": "user", "content": "¿Qué fármacos prolongan el QT?"}], add_generation_prompt=True,
                            enable_thinking=False, return_tensors="pt", return_dict=True).to(m.device)
y = m.generate(**x, max_new_tokens=300)
print(tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
print(m.bloq_ultimo["pesos"])           # qué bloques eligió el enrutador y con qué peso
```

Hace falta `trust_remote_code=True`: el código del modelo (`configuration_bloq.py`, `modeling_bloq.py`) va dentro de la carpeta del modelo. Funciona con `generate`, con caché, con lotes con relleno a la izquierda y con `device_map="auto"`.

| Método | Qué hace |
|---|---|
| `m.bloq_enrutar()` | el enrutador, como viene calibrado (lo normal) |
| `m.bloq_ancla()` | solo el ancla: el Qwen3-8B original, sin tocar |
| `m.bloq_fijar({"farmacologia": 0.75})` | pesos fijados a mano (un dict, o un tensor `[N]` o `[B, N]`) |
| `m.bloq_ultimo` | la evidencia y los pesos de la última petición |

## Cómo se montan

<p align="center"><img src="docs/img/montaje.svg" alt="Los bloques de área se mezclan con el FFN del ancla en las capas 8 a 27" width="100%"></p>

En cada capa del tramo 8–27, la atención queda intacta y el FFN se sustituye por una mezcla, calculada en fp32:

```
y = ancla(x) + w · Σᵢ pᵢ · (bloqueᵢ(x) − ancla(x))
```

El enrutador por **evidencia** decide los pesos `pᵢ`:

1. Antes de generar, mide con cada bloque, de uno en uno, el log p medio del mensaje del usuario: el bloque que mejor «reconoce» el mensaje es el que más sabe de él. Son N pasadas del prompt, una por bloque.
2. Reparte con `softmax(evidencia / τ)`.
3. Se queda con los `k` mejores, renormaliza y multiplica por `w`.

Los pesos se fijan una vez por secuencia, con el mensaje; al generar ya no cambian, y solo se calculan los `k` bloques elegidos. `τ`, `k` y `w` se calibran para cada tarea (ver `calibrar.py`) y quedan en `config.json`. Los de partida de BLOQ_v0 son τ = 0,0949, k = 2 y w = 0,75.

## Del texto al modelo

<p align="center"><img src="docs/img/flujo.svg" alt="Entrenar un bloque, calibrar, empaquetar y usar" width="100%"></p>

Cada bloque se entrena por separado, cuando y donde su autor puede. Solo el bloque de área necesita los textos, y esos textos no salen del equipo donde se entrena: lo que sale es la pieza, un archivo de pesos con su ficha.

### 1. Entrenar un bloque de área: `entrenar_experto.py`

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

### 4. Usar y evaluar: `evaluar.py`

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

### Lo que valida BLOQ_v0, y lo que todavía no

Valida el concepto. Bloques entrenados por separado y enrutados por evidencia:
- mejoran al ancla sin empeorarla;
- mejoran sobre todo en español, también en exámenes reales (HEAD-QA);
- cuestan unas 10 veces menos de entrenar que una LoRA sobre un modelo de 40B.

### BLOQ frente a fusionar los mismos bloques

Con los mismos 11 bloques, montarlos con el enrutador de BLOQ o sumarlos a los pesos del ancla da **el mismo acierto**. Diferencia con el ancla en puntos (IC 95 %, 23.253 preguntas, diciembre de 2026):

| Montaje | Test de las áreas | En español | Benchmarks | Trazabilidad | Coste de servirlo |
|---|---|---|---|---|---|
| BLOQ_v0 (enrutador de evidencia) | +1,8 [+1,2, +2,5] | +3,1 [+2,1, +4,3] | +1,3 [+0,8, +1,8] | sí: qué bloque respondió cada pregunta | ancla + una pasada de evidencia por bloque (42 min en el test) |
| Task arithmetic (λ = 0,05) | +2,4 [+1,7, +3,0] | +4,0 [+3,0, +5,0] | +1,7 [+1,2, +2,2] | no | como el ancla (3,6 min) |
| TIES (λ = 0,3) | +2,2 [+1,5, +2,8] | +3,6 [+2,6, +4,6] | +0,9 [+0,4, +1,4] | no | como el ancla |
| DARE (λ = 0,09) | +2,2 [+1,6, +2,9] | +3,4 [+2,4, +4,4] | +0,3 [−0,2, +0,9] | no | como el ancla |

La fusión iguala a BLOQ o lo supera por poco. Task arithmetic queda +0,5 por encima en el test de las áreas, con un IC que apenas excluye el cero. Lo que BLOQ ofrece a cambio de su coste es **trazabilidad**: en cada respuesta se sabe qué bloque, y por tanto qué dueño de los datos, intervino. Para una pieza dentro de un proceso de hospital eso puede pesar más que medio punto de acierto. Las dos opciones usan las mismas piezas, entrenadas cada una con un solo dueño. Si no hace falta trazar, los bloques se pueden fusionar en pesos y servir gratis.

Dos observaciones más:
- **Más bloques no han dado más acierto.** Con 5 bloques, BLOQ recalibrado mejora al ancla +2,6 en las áreas. La fusión con 5 acierta en total lo mismo que con 11.
- **La mejora no parece ser conocimiento de cada área.** Con 5 bloques, las áreas sin su bloque mejoran igual que las que lo tienen (+2,5 frente a +2,6). Los bloques aportan sobre todo algo común, la forma del texto médico y el español, más que hechos nuevos.

No se ha medido lo que más interesa para una tarea concreta de hospital. Hace falta RAG difícil: aquí el ancla ya acierta el 98 % con fragmentos, y no queda margen. Y hace falta perplejidad sobre textos con la forma que vio cada bloque.

El código está en este repositorio:
- [`fusionar.py`](fusionar.py) hace task arithmetic, TIES y DARE con λ elegida en la misma validación que BLOQ, y una variante «enrutada en pesos». Esa variante solo es práctica con k = 1, porque con pesos continuos fusiona una vez por pregunta.
- [`comparar.py`](comparar.py) da las diferencias pareadas con su IC.
- [`btx.py`](btx.py) monta BTX solo con los enrutadores. No se ha lanzado: BTX junta los textos de todos los dueños, que es justo lo que BLOQ evita, así que no es un rival comparable.

## Lo que hemos medido, y lo que no

<p align="center"><img src="docs/img/resultados.svg" alt="Acierto en las 11 áreas y coste de entrenar un área" width="100%"></p>

Medido en la fase 1 (diciembre de 2026), con preguntas tipo test de 11 áreas médicas sacadas de literatura abierta, en español e inglés. Acierto en %, con IC 95 %.

| Comparación | Resultado |
|---|---|
| BLOQ_v0 frente a su ancla, Qwen3-8B (las 11 áreas) | 64,2 frente a 62,3: **+2,0 [+1,2, +2,7]** |
| BLOQ_v0 frente a ALIA-40b sin afinar (las 11 áreas) | 64,2 frente a 59,3: **+4,9** (~2,9 los pone Qwen y ~2,0 los bloques) |
| Misma base y mismos textos: 11 bloques frente a una LoRA de Qwen3-8B | bloques +2,0 con 7,6 GPU-h; LoRA −0,0 con 26,5 GPU-h |

**Frente a un modelo grande afinado:** Para comparar con el mismo tipo de afinado en un modelo de tamaño parecido, se entrenó una LoRA de ALIA-40b (con KL) en ciencias básicas: el mismo texto que vio el bloque de ese tema. Se mide en las 872 preguntas de ese tema.

| En ciencias básicas | Resultado |
|---|---|
| Qwen3-8B + bloque del tema frente a ALIA-40b + LoRA del tema | **+3,9 [0,0, +7,9]** |
| Lo que gana cada uno sobre su base | bloque +2,2 [−0,2, +4,8]; LoRA +0,0 [−2,2, +2,2] |
| …en español | bloque **+5,5 [+2,5, +8,8]**; LoRA +0,9 |
| Coste de entrenar el tema (~20 M tokens) | **bloque 0,70 GPU-h; LoRA de ALIA-40b 7,10 GPU-h (~10 veces menos)** |

**Benchmarks externos.** Preguntas públicas que no hemos escrito nosotros. No se usaron para entrenar los bloques ni para calibrar el enrutador, que se ajustó con la validación propia de la fase 1. Acierto en %, BLOQ_v0 frente a su ancla con el modelo empaquetado:

| Benchmark (preguntas) | Ancla | BLOQ_v0 | Diferencia [IC 95 %] |
|---|---|---|---|
| HEAD-QA en español: exámenes MIR, EIR, FIR y otros (2.742) | 71,0 | 73,7 | **+2,7 [+1,6, +3,9]** |
| HEAD-QA en inglés: las mismas preguntas, traducidas (2.742) | 75,9 | 76,0 | +0,2 [−0,8, +1,1] |
| MedMCQA: exámenes de posgrado médico de la India (4.183) | 57,1 | 58,5 | **+1,3 [+0,4, +2,3]** |
| MedQA: estilo USMLE (1.273) | 62,5 | 63,3 | +0,8 [−0,8, +2,4] |
| MMLU, temas médicos (1.089) | 79,3 | 79,3 | 0,0 [−1,4, +1,4] |
| PubMedQA (500) | 70,6 | 73,8 | **+3,2 [+1,4, +5,2]** |
| **Los seis juntos (12.529)** | 67,3 | 68,6 | **+1,3 [+0,8, +1,8]** |

El IC es por bootstrap pareado por pregunta (2.000 remuestreos). Va en negrita cuando no incluye el cero. BLOQ_v0 no empeora en ninguno: donde no mejora, se queda igual que el ancla.

### En español

<p align="center"><img src="docs/img/espanol.svg" alt="En español, BLOQ_v0 acierta más que Qwen3-8B, Qwen3-8B con LoRA y ALIA-40b" width="100%"></p>

Donde más se nota BLOQ es en español. El ancla, Qwen3-8B, es más flojo en español que en inglés (59,8 frente a 64,7 en el test de las áreas), y ahí es donde los bloques tienen más que aportar.

| Modelo | Test de las 11 áreas, en español (4.487) | HEAD-QA en español (2.742) |
|---|---|---|
| **BLOQ_v0** (Qwen3-8B + 11 bloques) | **63,0** | **73,7** |
| Qwen3-8B + LoRA (los mismos textos) | 61,8 | 67,8 |
| Qwen3-8B, el ancla sola | 59,8 | 71,0 |
| ALIA-40b, sin afinar | 58,6 | 70,5 |
| ALIA-40b + LoRA de las 11 áreas* | 50,4 | 52,4 |

*Finetunning inestable con KL que rompía el modelo, no se incluye en la gráfica completa porque se desistió de reentrenamiento por alto coste que suponía arreglarlo, se ajustó 1 LoRA a un área para comparativas en esta área.

- **Frente a su ancla:** +3,1 puntos [IC 95 %: +2,1, +4,1] en el test en español, frente a +0,5 [−0,4, +1,4] en inglés.
- **HEAD-QA** son preguntas de exámenes reales de acceso a la formación sanitaria especializada en España (MIR, EIR, FIR y otros): no las generamos nosotros. BLOQ_v0 sube **+2,7 puntos [IC 95 %: +1,6, +3,9]** sobre el ancla: acierta 164 preguntas que el ancla falla y falla 90 que el ancla acierta (McNemar, p < 0,001). Supera también a ALIA-40b, un modelo cinco veces mayor y entrenado con mucho texto en español. Con las mismas preguntas traducidas al inglés, la mejora se queda en +0,2 [−0,8, +1,1]: lo que aportan los bloques se nota sobre todo en español.
- **Con el mismo tipo de afinado en un 40B** (la LoRA de ALIA de un solo tema, ciencias básicas): en español el bloque gana +5,5 [+2,5, +8,8] sobre su base y la LoRA +0,9.
- **Afinar no basta:** la LoRA de Qwen3-8B con los mismos textos mejora algo el test en español (+1,9), pero baja unos 3 puntos en HEAD-QA; los bloques mejoran los dos.

BLOQ_v0 y el ancla, medidos con el modelo empaquetado; el resto, en la fase 1, con las mismas preguntas.

Lo que se puede afirmar:

- **Coste.** Con el mismo texto, un bloque cuesta unas 10 veces menos de entrenar que una LoRA sobre un modelo de 40B, y rinde igual o algo más. Parte de la diferencia viene de nuestra implementación de cada entrenamiento.
- **Rendimiento.** Ligeramente mejor que el 40B: con claridad frente al 40B sin afinar (+4,9); frente al 40B afinado con la LoRA de un solo tema, +3,9 en el límite de la significación. La ventaja del bloque se ve con claridad **en español**.

Lo que falta: la LoRA de ALIA-40b con las 11 áreas a la vez se entrenó sin KL y salió rota (53,8 %), así que no sirve de comparación. Faltan también:

- un 40B afinado con KL en todas las áreas;
- RAG difícil y perplejidad sobre texto apartado de cada bloque, para medir lo que aporta la forma del texto más que el conocimiento (ver [BLOQ frente a fusionar los mismos bloques](#bloq-frente-a-fusionar-los-mismos-bloques));
- benchmarks externos más amplios, más rivales y evaluación humana. Las preguntas son sintéticas, generadas por un LLM a partir de literatura abierta.

## Crece por piezas

<p align="center"><img src="docs/img/al_dia.svg" alt="Añadir un bloque nuevo o retirar uno sin rehacer el modelo" width="100%"></p>

No hay que reentrenar todo para mejorar: se añade o se cambia un bloque y se vuelve a calibrar el enrutador. Un bloque que falla se retira sin tocar el resto. Lo mismo vale para el conocimiento que caduca: una guía nueva es un bloque nuevo. *Está medido que un bloque nuevo aporta sin reentrenar nada más; falta medir si corrige lo que el ancla ya sabía y ha dejado de valer.*

## Privacidad: qué se puede decir

- **Los textos no salen.** El bloque de área se entrena en el equipo de quien tiene los textos; solo sale la pieza (pesos y ficha), y solo si se decide compartirla.
- **Cada dominio vive en un bloque identificable.** Si hay que retirar unos datos (derecho al olvido, fin de un convenio), se quita ese bloque y el modelo sigue funcionando sin reentrenar.
- **El ancla no se toca.** Todo lo aprendido está en los bloques, y se puede auditar bloque a bloque: `experto.json` dice con qué textos (y sus huellas), con qué receta y con qué coste se hizo.
- **Lo que todavía no está medido: cuánto memoriza un bloque.** Un FFN afinado *puede* recordar texto literal, como cualquier modelo entrenado. Antes de afirmar nada hay que medirlo con **canarios** (frases únicas insertadas en el corpus: ¿las reproduce?) y con un **ataque de pertenencia** (¿se puede saber qué textos estaban?), frente a una LoRA del modelo grande con los mismos datos. Por eso el proyecto no confía la protección a que el bloque olvide: su protocolo pide anonimizar los textos no públicos antes de entrenar (la anonimización todavía no está en este código).

## Límites conocidos de BLOQ_v0

- La receta de los bloques entrena respuestas de una frase, así que el modelo tiende a contestar corto dado que se busca un modelo usable en la práctica, corto, conciso con preguntas programáticas para ser parte de una cadena de automatización. En las preguntas abiertas del tema medido cubre menos puntos clave que el ancla: 17,9 % frente a 19,6 %.
- El enrutador elige primero al bloque «dueño» del tema solo en una parte de las preguntas (está en `bloq.json`). Ajuste previo para tarea de k expertos a levantar y n ponderaciones.
- Con 11 bloques, el enrutador hace 11 pasadas del prompt antes de la primera palabra. Generar cuesta lo del ancla más 2 FFN.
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
fusionar.py                   los mismos bloques por fusión de pesos: task arithmetic, TIES, DARE y enrutada en pesos
btx.py                        los mismos bloques como mezcla de expertos por token (BTX, solo los enrutadores)
comparar.py                   acierto y diferencias pareadas con IC 95 % entre evaluaciones
docs/hardware.md              qué GPU hace falta para entrenar un experto (medido y estimado)
docs/img/                     las figuras de este README (generar_figuras.py las rehace)
```

## Autoría

Idea, diseño y dirección: [Ramses Marrero (@ramsestein)](https://github.com/ramsestein), AI-Lab, Hospital Clínic de Barcelona.

---

<p align="center"><sub>Proyecto BLOQs · AI-Lab · Hospital Clínic de Barcelona</sub></p>
