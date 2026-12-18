#!/usr/bin/env python3
"""Mide un modelo en tareas tipo test por la letra (log p de « A» … « E» tras «La respuesta correcta es» / «The correct answer is»).

Vale para cualquier modelo de Hugging Face y para un BLOQ empaquetado (trust_remote_code): con el BLOQ, cada pregunta pasa por el
enrutador de dentro del modelo, como al usarlo de verdad, y se guarda qué expertos eligió.

Ejemplos:
  python evaluar.py --modelo BLOQ_v0 --tarea tareas/fase1_test.jsonl tareas/bench.jsonl --salida eval/bloq_v0.json
  python evaluar.py --modelo BLOQ_v0 --modo ancla --tarea tareas/fase1_test.jsonl --salida eval/ancla.json
  python evaluar.py --modelo Qwen/Qwen3-8B --adaptador lora/ --tarea tareas/fase1_test.jsonl --salida eval/qwen_lora.json
  # en varias GPU: una parte en cada una y luego juntar
  CUDA_VISIBLE_DEVICES=0 python evaluar.py --modelo BLOQ_v0 --tarea t.jsonl --parte 1/2 --salida eval/p1.json &
  CUDA_VISIBLE_DEVICES=1 python evaluar.py --modelo BLOQ_v0 --tarea t.jsonl --parte 2/2 --salida eval/p2.json; wait
  python evaluar.py --juntar eval/p1.json eval/p2.json --salida eval/bloq_v0.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bloqs import comun as C  # noqa: E402


def resumen(el, items, nombres=None, W=None):
    resp = np.array([it["respuesta"] for it in items])
    el = np.asarray(el)
    ok = el == resp
    grupos = {}
    for i, it in enumerate(items):
        partes = it.get("grupo", "-").split("|")
        for clave in {"todo", f"idioma:{it['idioma']}", f"tipo:{partes[0]}", f"{partes[0]}:{partes[1]}" if len(partes) > 1 else partes[0],
                      f"tipo:{partes[0]}:{it['idioma']}"}:
            grupos.setdefault(clave, []).append(i)
    out = {k: {"n": len(v), "acierto": round(float(100 * ok[v].mean()), 2)} for k, v in sorted(grupos.items())}
    pe = np.bincount(el, minlength=5) / max(1, len(el))
    out["letra_mas_elegida"] = {"letra": "ABCDE"[int(pe.argmax())], "pct": round(float(100 * pe.max()), 1),
                                "pct_en_respuestas": round(float(100 * (resp == pe.argmax()).mean()), 1)}
    if W is not None and nombres:
        W = np.asarray(W)
        con_dueno = [i for i, it in enumerate(items) if it.get("duenos")]
        out["enrutador"] = {"uso_pct": {n: round(float(100 * (W[:, j] > 0).mean()), 1) for j, n in enumerate(nombres)}}
        if con_dueno:
            out["enrutador"]["dueno_primero_pct"] = round(float(100 * np.mean([nombres[int(W[i].argmax())] in items[i]["duenos"] for i in con_dueno])), 1)
    return out


def _meta(it):
    return {k: it.get(k) for k in ("id", "grupo", "idioma", "respuesta", "duenos")}


def juntar(a):
    ps = [C.leer(f) for f in a.juntar]
    if any(p is None for p in ps):
        raise SystemExit("falta alguna parte")
    items = [m for p in ps for m in p["items"]]
    el = [e for p in ps for e in p["eleccion"]]
    W = [w for p in ps for w in (p.get("pesos") or [])] or None
    out = {**{k: ps[0].get(k) for k in ("modelo", "modo", "adaptador", "tareas", "gpu", "router", "expertos")}, "partes": len(ps),
           "segundos": round(sum(p["segundos"] for p in ps), 1), "resumen": resumen(el, items, ps[0].get("expertos"), W),
           "items": items, "eleccion": el}
    if W:
        out["pesos"] = W
    C.escribir(a.salida, out)
    C.log(f"juntadas {len(ps)} partes: acierto {out['resumen']['todo']['acierto']} % en {len(items)} preguntas -> {a.salida}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", help="repo de Hugging Face o carpeta (un BLOQ empaquetado o cualquier modelo causal)")
    ap.add_argument("--tarea", nargs="+")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--modo", choices=("router", "ancla"), default="router", help="(solo BLOQ) el enrutador o solo el ancla")
    ap.add_argument("--tau", type=float, default=None, help="(solo BLOQ) otra tau para el enrutador, en vez de la de config.json")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--peso", type=float, default=None)
    ap.add_argument("--adaptador", default=None, help="carpeta de una LoRA (peft) que poner encima")
    ap.add_argument("--tokens-lote", type=int, default=16384)
    ap.add_argument("--max-items", type=int, default=0, help="como mucho tantas preguntas (muestra con semilla fija)")
    ap.add_argument("--parte", default="", help="k/n: solo esa parte de las preguntas")
    ap.add_argument("--juntar", nargs="+", help="partes (salidas con --parte) que juntar en --salida")
    a = ap.parse_args()
    if a.juntar:
        return juntar(a)
    if not (a.modelo and a.tarea):
        ap.error("hacen falta --modelo y --tarea (o --juntar)")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    cuda = torch.cuda.is_available()
    tok = AutoTokenizer.from_pretrained(a.modelo, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(a.modelo, trust_remote_code=True, dtype=torch.bfloat16 if cuda else torch.float32,
                                             device_map="auto" if cuda else None).eval()
    if a.adaptador:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, a.adaptador).eval()
    es_bloq = hasattr(m, "bloq_nombres")
    if es_bloq:
        for k in ("tau", "k", "peso"):
            if getattr(a, k) is not None:
                m.config.bloq_router[k] = getattr(a, k)
        if a.modo == "ancla":
            m.bloq_ancla()
    items = []
    for f in a.tarea:
        items += C.leer_tarea(f)
    if a.max_items and len(items) > a.max_items:
        items = [items[i] for i in sorted(C.rng("bloq:evaluar").permutation(len(items))[:a.max_items].tolist())]
    items = C.parte(items, a.parte)
    C.log(f"{a.modelo}{' (BLOQ, ' + a.modo + ')' if es_bloq else ''}: {len(items)} preguntas{' (parte ' + a.parte + ')' if a.parte else ''}")
    reg = []
    z = C.puntuar(torch, m, tok, items, a.tokens_lote, registro=reg)
    W = reg[0] if reg else None
    el = z.argmax(1).astype(int).tolist()
    out = {"modelo": a.modelo, "modo": a.modo if es_bloq else None, "adaptador": a.adaptador, "parte": a.parte or None,
           "router": {k: m.config.bloq_router[k] for k in ("tau", "k", "peso")} if es_bloq and a.modo == "router" else None,
           "tareas": [{"archivo": f, "sha256": C.sha_archivo(f)} for f in a.tarea], "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
           "segundos": round(time.time() - t0, 1), "resumen": resumen(el, items, m.bloq_nombres if es_bloq else None, W),
           "items": [_meta(it) for it in items], "eleccion": el}
    if W is not None:
        out["pesos"] = np.round(W, 4).tolist()
        out["expertos"] = m.bloq_nombres
    C.escribir(a.salida, out)
    C.log(f"acierto {out['resumen']['todo']['acierto']} % en {len(items)} preguntas ({out['segundos'] / 60:.1f} min) -> {a.salida}")


if __name__ == "__main__":
    main()
