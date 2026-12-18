#!/usr/bin/env python3
"""Empaqueta un BLOQ: ancla + expertos + calibración -> una carpeta de Hugging Face autocontenida que se carga con
    AutoModelForCausalLM.from_pretrained(carpeta, trust_remote_code=True)
y genera con el enrutador dentro (modeling_bloq.py va en la carpeta).

Contenido de la carpeta:
  config.json                      la del ancla + bloq_tramo, bloq_expertos, bloq_router (de la calibración) y auto_map
  model-0000X-of-0000N.safetensors  los pesos del ancla (nombres sin tocar) y los de los expertos (model.layers.L.mlp.expertos.I.*)
  model.safetensors.index.json
  configuration_bloq.py, modeling_bloq.py
  tokenizer*, vocab.json, merges.txt, generation_config.json   del ancla
  bloq.json                        nombre, versión, ancla, expertos (sus experto.json resumidos y su sha256), calibración
  expertos/<nombre>.json           el experto.json completo de cada uno
  README.md                        la ficha del modelo

Los pesos se copian tensor a tensor (no se carga el modelo): basta con RAM para un fragmento.

Ejemplo:
  python empaquetar.py --expertos expertos/* --calibracion calibracion.json --salida BLOQ_v0 --nombre BLOQ_v0
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bloqs import comun as C  # noqa: E402

AQUI = Path(__file__).resolve().parent
ARCHIVOS_TOK = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
                "generation_config.json", "chat_template.jinja", "LICENSE")


def carpeta_ancla(ancla):
    p = Path(ancla)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(ancla, allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja", "LICENSE"]))


class Fragmentos:
    """Escribe tensores en fragmentos de como mucho `tope` bytes y el índice de Hugging Face."""

    def __init__(self, salida, tope):
        self.salida, self.tope, self.actual, self.bytes, self.n, self.mapa, self.total = Path(salida), tope, {}, 0, 0, {}, 0

    def poner(self, nombre, t):
        b = t.numel() * t.element_size()
        if self.actual and self.bytes + b > self.tope:
            self.cerrar()
        self.actual[nombre] = t.contiguous()
        self.bytes += b
        self.total += b

    def cerrar(self):
        from safetensors.torch import save_file
        if not self.actual:
            return
        self.n += 1
        f = f"parcial-{self.n:05d}.safetensors"
        save_file(self.actual, str(self.salida / f), metadata={"format": "pt"})
        for k in self.actual:
            self.mapa[k] = f
        C.log(f"  fragmento {self.n}: {len(self.actual)} tensores, {self.bytes / 2 ** 30:.2f} GB")
        self.actual, self.bytes = {}, 0

    def terminar(self):
        self.cerrar()
        nombres = {}
        for i in range(1, self.n + 1):
            nuevo = f"model-{i:05d}-of-{self.n:05d}.safetensors"
            os.replace(self.salida / f"parcial-{i:05d}.safetensors", self.salida / nuevo)
            nombres[f"parcial-{i:05d}.safetensors"] = nuevo
        C.escribir(self.salida / "model.safetensors.index.json",
                   {"metadata": {"total_size": self.total}, "weight_map": {k: nombres[v] for k, v in sorted(self.mapa.items())}})


def resumen_experto(f):
    e = f.get("entrenamiento") or {}
    d = f.get("datos") or {}
    return {"nombre": f["nombre"], "descripcion": f.get("descripcion", ""), "parametros": f.get("parametros"), "sha256": f["pesos"]["sha256"],
            "tokens_texto": e.get("tokens_texto"), "gpu": e.get("gpu"), "segundos": e.get("segundos"), "tok_s": e.get("tok_s"),
            "documentos": d.get("documentos"), "preguntas_propias": d.get("preguntas_propias")}


def ficha_modelo(nombre, cfg, fichas, cal, resultados, n_param, n_activos):
    r = cfg.bloq_router
    filas = "\n".join(f"| {f['nombre']} | {f.get('descripcion', '')} | {(f.get('entrenamiento') or {}).get('tokens_texto') or '—'} | "
                      f"{(f.get('entrenamiento') or {}).get('gpu') or '—'} | {round(((f.get('entrenamiento') or {}).get('segundos') or 0) / 60) or '—'} |"
                      for f in fichas)
    cal_txt = "Sin calibración: valores por defecto."
    if cal:
        v = cal["validacion"]
        cal_txt = (f"Calibrado con {v['n']} preguntas de validación (`{Path(v['archivo']).name}`): "
                   f"elegido **{v['elegido']}**. Ver `bloq.json` para la rejilla entera.")
        if cal.get("test"):
            t = cal["test"]
            cal_txt += (f"\n\nEn test ({t['n']} preguntas, sin reajustar): ancla {t['ancla']['acierto']} %, BLOQ {t['elegido']['acierto']} % "
                        f"(diferencia {t['elegido_vs_ancla'][0]} puntos, IC 95 % [{t['elegido_vs_ancla'][1]}, {t['elegido_vs_ancla'][2]}]).")
    res_txt = ""
    if resultados:
        res_txt = "\n## Resultados\n\n" + "\n".join(f"- {k}: {v}" for k, v in resultados.items()) + "\n"
    return f"""---
license: apache-2.0
base_model: {fichas[0]['ancla']}
library_name: transformers
pipeline_tag: text-generation
language: [es, en]
tags: [bloq, mixture-of-experts, medical]
---

# {nombre}

Modelo BLOQ: **{fichas[0]['ancla']}** congelado (el ancla) con **{len(fichas)} expertos FFN** en las capas {cfg.bloq_tramo[0]}–{cfg.bloq_tramo[1] - 1}
y un enrutador por secuencia. Cada experto es una copia del FFN de esas capas afinada con los textos de un dominio; todo lo demás
(atención, otras capas, embeddings, cabeza) es el ancla sin tocar.

- Parámetros guardados: **{n_param / 1e9:.1f} B**; activos por token: **~{n_activos / 1e9:.1f} B** (ancla + {r['k']} expertos).
- Enrutador: antes de generar mide, con cada experto solo, el log p medio del mensaje del usuario; reparte con softmax(ev / {r['tau']}),
  se queda con los {r['k']} mejores y mezcla en cada capa del tramo: `ancla + {r['peso']} · Σ pᵢ (expertoᵢ − ancla)`.
  Coste: {len(fichas)} pasadas del prompt antes de la primera palabra.

## Uso

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("{nombre}", trust_remote_code=True)
m = AutoModelForCausalLM.from_pretrained("{nombre}", trust_remote_code=True, dtype="bfloat16", device_map="auto")
x = tok.apply_chat_template([{{"role": "user", "content": "¿Qué fármacos prolongan el QT?"}}], add_generation_prompt=True,
                            enable_thinking=False, return_tensors="pt", return_dict=True).to(m.device)
y = m.generate(**x, max_new_tokens=300)
print(tok.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True))
print(m.bloq_ultimo["pesos"])      # qué expertos eligió
```

`m.bloq_ancla()` usa solo el ancla; `m.bloq_fijar({{"{fichas[0]['nombre']}": 0.75}})` fija los pesos a mano; `m.bloq_enrutar()` vuelve al enrutador.
Hace falta `trust_remote_code=True` (sin él no carga: `model_type` es `bloq`). Usa la plantilla de chat sin pensamiento.

## Expertos

| Experto | Dominio | Tokens de texto | GPU | Minutos |
|---|---|---|---|---|
{filas}

## Calibración

{cal_txt}
{res_txt}
## Límites

- Primer modelo de prueba. Las mejoras medidas son pequeñas y sobre preguntas sintéticas de la literatura abierta.
- La receta de los expertos entrena respuestas de una frase: el modelo tiende a contestar corto.
- El enrutador elige al experto "dueño" del tema primero solo en una parte de las preguntas; ver `bloq.json`.
- Datos: lo aprendido de cada dominio está en su experto (`expertos/*.json` dice con qué textos se entrenó); quitar un experto quita
  ese dominio sin reentrenar. Cuánto memoriza un experto de su texto **no está medido**.
- No es un producto sanitario ni sustituye el juicio clínico.
"""


def solo_ficha(a):
    from types import SimpleNamespace
    S = Path(a.salida)
    b, c = C.leer(S / "bloq.json"), C.leer(S / "config.json")
    if not b or not c:
        raise SystemExit(f"{S}: no hay un modelo empaquetado (bloq.json, config.json)")
    fichas = [C.leer(S / "expertos" / f"{n}.json") for n in c["bloq_expertos"]]
    cal = C.leer(a.calibracion) if a.calibracion else b.get("calibracion")
    resultados = C.leer(a.resultados) if a.resultados else b.get("resultados")
    cfg = SimpleNamespace(bloq_tramo=c["bloq_tramo"], bloq_router=c["bloq_router"])
    b.update(calibracion=cal, resultados=resultados)
    C.escribir(S / "bloq.json", b)
    (S / "README.md").write_text(ficha_modelo(a.nombre, cfg, fichas, cal, resultados, b["parametros"], b["parametros_activos_por_token"]), encoding="utf-8")
    C.log(f"ficha de {S} reescrita")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expertos", nargs="+", required=True)
    ap.add_argument("--calibracion", default=None, help="calibracion.json de calibrar.py (si no, el enrutador por defecto)")
    ap.add_argument("--ancla", default=None, help="por defecto, la de los expertos; o una carpeta local con ella")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--nombre", default="BLOQ")
    ap.add_argument("--version", default="0")
    ap.add_argument("--resultados", default=None, help="json {etiqueta: texto} para la ficha (opcional)")
    ap.add_argument("--fragmento-gb", type=float, default=5.0)
    ap.add_argument("--comprobar-sha", action="store_true", help="comprueba el sha256 de cada experto (lento con 11 × 6 GB)")
    ap.add_argument("--solo-ficha", action="store_true", help="solo reescribe README.md y bloq.json de un modelo ya empaquetado (p. ej. con --resultados)")
    a = ap.parse_args()
    if a.solo_ficha:
        return solo_ficha(a)
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    t0 = time.time()
    fichas, rutas = zip(*[C.leer_experto(d) for d in a.expertos])
    ancla, tramo = C.comprobar_compatibles(list(fichas))
    cal = C.leer(a.calibracion) if a.calibracion else None
    if cal:
        if cal.get("formato") != C.FORMATO_CALIBRACION:
            raise SystemExit(f"{a.calibracion} no es una calibración de bloqs")
        if [e["nombre"] for e in cal["expertos"]] != [f["nombre"] for f in fichas]:
            raise SystemExit(f"la calibración es de los expertos {[e['nombre'] for e in cal['expertos']]}, no de {[f['nombre'] for f in fichas]} (mismo orden)")
        malos = [f["nombre"] for f, e in zip(fichas, cal["expertos"]) if f["pesos"]["sha256"] != e["sha256"]]
        if malos:
            raise SystemExit(f"la calibración se hizo con otros pesos de {malos}")
    if a.comprobar_sha:
        for f, p in zip(fichas, rutas):
            if C.sha_archivo(p) != f["pesos"]["sha256"]:
                raise SystemExit(f"{p}: el sha256 no es el de experto.json")
    A = carpeta_ancla(a.ancla or ancla)
    S = Path(a.salida)
    if (S / "config.json").exists():
        raise SystemExit(f"{S} ya tiene un modelo; bórralo o elige otra salida")
    S.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(A))
    router = {**(cal["router"] if cal else {}), "plantilla": C.plantilla_router(tok)}
    cfg = C.config_bloq(str(A), tramo, [f["nombre"] for f in fichas], router)
    cfg.bloq_version = a.version
    cfg.architectures = ["BloqForCausalLM"]
    cfg.auto_map = {"AutoConfig": "configuration_bloq.BloqConfig", "AutoModelForCausalLM": "modeling_bloq.BloqForCausalLM"}
    try:
        cfg.dtype = "bfloat16"
    except Exception:
        cfg.torch_dtype = "bfloat16"
    cfg.save_pretrained(str(S))
    # pesos: los del ancla tal cual y los de cada experto con su nombre en el modelo
    fr = Fragmentos(S, int(a.fragmento_gb * 2 ** 30))
    n_param = 0
    archivos = sorted(A.glob("*.safetensors"))
    if not archivos:
        raise SystemExit(f"{A}: el ancla no tiene pesos .safetensors")
    for f in archivos:
        with safe_open(str(f), framework="pt") as g:
            for k in g.keys():
                t = g.get_tensor(k)
                t = t.to(torch.bfloat16) if t.is_floating_point() else t
                n_param += t.numel()
                fr.poner(k, t)
    lo, hi = tramo
    for i, (f, p) in enumerate(zip(fichas, rutas)):
        fmt = f["pesos"].get("claves", "bloq")
        with safe_open(str(p), framework="pt") as g:
            for l in range(lo, hi):
                for pr in C.PROYECCIONES:
                    t = g.get_tensor(C.clave_experto(fmt, l, pr)).to(torch.bfloat16)
                    n_param += t.numel()
                    fr.poner(f"model.layers.{l}.mlp.expertos.{i}.{pr}.weight", t)
        C.log(f"experto {i + 1}/{len(fichas)}: {f['nombre']}")
    fr.terminar()
    for x in ARCHIVOS_TOK:
        if (A / x).exists():
            shutil.copy2(A / x, S / x)
    tok.padding_side = "left"                             # (modelo solo-decodificador: para generar en lote)
    tok.save_pretrained(str(S))
    for x in ("configuration_bloq.py", "modeling_bloq.py"):
        shutil.copy2(AQUI / "bloqs" / x, S / x)
    (S / "expertos").mkdir(exist_ok=True)
    for f in fichas:
        C.escribir(S / "expertos" / f"{f['nombre']}.json", f)
    n_exp = len(C.PROYECCIONES) * cfg.hidden_size * cfg.intermediate_size * (hi - lo)
    n_activos = n_param - len(fichas) * n_exp + cfg.bloq_router["k"] * n_exp
    C.escribir(S / "bloq.json", {"nombre": a.nombre, "version": a.version, "formato": "bloq-modelo-1", "fecha": time.strftime("%Y-%m-%d"), "ancla": ancla,
                                 "tramo": tramo, "parametros": n_param, "parametros_activos_por_token": n_activos, "router": cfg.bloq_router,
                                 "expertos": [resumen_experto(f) for f in fichas], "calibracion": cal})
    resultados = C.leer(a.resultados) if a.resultados else None
    (S / "README.md").write_text(ficha_modelo(a.nombre, cfg, list(fichas), cal, resultados, n_param, n_activos), encoding="utf-8")
    C.log(f"{a.nombre} en {S}: {n_param / 1e9:.2f} B parámetros ({fr.total / 2 ** 30:.1f} GB, {fr.n} fragmentos), "
          f"~{n_activos / 1e9:.1f} B activos por token ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
