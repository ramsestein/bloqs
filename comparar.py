#!/usr/bin/env python3
"""Compara evaluaciones de evaluar.py (o de fusionar.py y btx.py) pregunta a pregunta: acierto de cada modelo por conjunto y
diferencia con uno o varios de referencia, con su IC 95 % por bootstrap pareado (2.000 remuestreos, semilla 0).

Las preguntas se emparejan por su «grupo» (tipo|área o benchmark|idioma|id); solo cuentan las que están en todas las evaluaciones.
Con --cubiertas (los bloques montados, si no son todos), el test de las áreas se parte además en las preguntas de un área con su
bloque montado y las de un área sin él.

Ejemplo:
  python comparar.py --eval "ancla=eval/ancla.json" "BLOQ_v0=eval/bloq.json" "TIES=fusion/eval/ties.json" \\
      --ref ancla BLOQ_v0 --salida comparacion.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bloqs import comun as C  # noqa: E402

CONJUNTOS = (("Test de las áreas", "area", None), ("  en español", "area", "es"), ("  en inglés", "area", "en"),
             ("Cruzado (dos áreas)", "cruz", None), ("Con fragmentos (RAG)", "rag", None), ("Benchmarks (los juntos)", "bench", None))


def ic(d, B=2000, semilla=0):
    d = np.asarray(d, float) * 100
    r = np.random.default_rng(semilla)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [round(float(d.mean()), 2), round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]


def fmt(x):
    return f"{x:+.1f}".replace("-", "−")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", nargs="+", required=True, help="«nombre=ruta» de cada evaluación (en el orden de las columnas)")
    ap.add_argument("--ref", nargs="+", required=True, help="nombres contra los que se mide la diferencia")
    ap.add_argument("--salida", required=True, help="markdown; al lado, el mismo nombre con .json")
    ap.add_argument("--titulo", default="Comparación pregunta a pregunta")
    ap.add_argument("--cubiertas", default="", help="nombres de los bloques montados, separados por comas")
    a = ap.parse_args()
    ev, duenos = {}, {}
    for x in a.eval:
        nombre, ruta = x.split("=", 1)
        e = C.leer(ruta)
        if not e:
            raise SystemExit(f"no se puede leer {ruta}")
        ev[nombre] = {m["grupo"]: int(el) == int(m["respuesta"]) for m, el in zip(e["items"], e["eleccion"])}
        ev[nombre + "\0"] = e
        for m in e["items"]:
            duenos.setdefault(m["grupo"], m.get("duenos") or [])
    nombres = [x.split("=", 1)[0] for x in a.eval]
    for r in a.ref:
        if r not in nombres:
            raise SystemExit(f"--ref {r}: no está entre las evaluaciones")
    comunes = set.intersection(*(set(ev[n]) for n in nombres))
    benches = sorted({g.split("|")[1] for g in comunes if g.startswith("bench|")})
    conj = list(CONJUNTOS)
    cub = {x for x in a.cubiertas.split(",") if x}
    if cub:
        conj[3:3] = [("  de un área con su bloque", "area+", None), ("  de un área sin su bloque", "area-", None)]
    conj += [(f"  {b}", "bench:" + b, None) for b in benches]

    def claves(tipo, idioma):
        if tipo in ("area+", "area-"):
            return sorted(g for g in comunes if g.split("|")[0] == "area" and (bool(cub & set(duenos.get(g, []))) == (tipo == "area+")))
        if tipo.startswith("bench:"):
            return sorted(g for g in comunes if g.startswith(f"bench|{tipo[6:]}|"))
        return sorted(g for g in comunes if g.split("|")[0] == tipo and (idioma is None or g.split("|")[2] == idioma))

    res = {"preguntas_comunes": len(comunes), "cubiertas": sorted(cub), "conjuntos": {}}
    L = [f"# {a.titulo}", "", f"{len(comunes)} preguntas comunes a todas las evaluaciones. Acierto en %; diferencias en puntos, con IC 95 % "
         "por bootstrap pareado por pregunta. En negrita, las diferencias cuyo IC no incluye el cero." +
         (f" Bloques montados: {', '.join(sorted(cub))}." if cub else ""), "",
         "## Acierto (%)", "", "| Conjunto | n | " + " | ".join(nombres) + " |", "|---|---|" + "---|" * len(nombres)]
    for et, tipo, idioma in conj:
        ks = claves(tipo, idioma)
        if not ks:
            continue
        acc = {n: round(float(100 * np.mean([ev[n][k] for k in ks])), 2) for n in nombres}
        dif = {r: {n: ic([int(ev[n][k]) - int(ev[r][k]) for k in ks]) for n in nombres if n != r} for r in a.ref}
        res["conjuntos"][et.strip()] = {"n": len(ks), "acierto": acc, "diferencia": dif}
        L.append(f"| {et} | {len(ks)} | " + " | ".join(f"{acc[n]:.1f}" for n in nombres) + " |")
    for r in a.ref:
        otros = [n for n in nombres if n != r]
        L += ["", f"## Diferencia frente a {r} (puntos)", "", "| Conjunto | " + " | ".join(otros) + " |", "|---|" + "---|" * len(otros)]
        for et, c in res["conjuntos"].items():
            celdas = []
            for n in otros:
                m, lo, hi = c["diferencia"][r][n]
                t = f"{fmt(m)} [{fmt(lo)}, {fmt(hi)}]"
                celdas.append(f"**{t}**" if lo > 0 or hi < 0 else t)
            L.append(f"| {et} | " + " | ".join(celdas) + " |")
    L += ["", "## Evaluaciones", "", "| Modelo | Qué es | GPU | Minutos de la evaluación |", "|---|---|---|---|"]
    for n in nombres:
        e = ev[n + "\0"]
        que = e.get("metodo") or (f"{e.get('modelo')} ({e.get('modo')})" if e.get("modo") else e.get("modelo"))
        if e.get("lambda") is not None:
            que += f", λ = {e['lambda']}"
        if e.get("router"):
            que += ", enrutador " + ", ".join(f"{k} = {v}" for k, v in e["router"].items())
        L.append(f"| {n} | {que} | {e.get('gpu')} | {e.get('segundos', 0) / 60:.1f} |")
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.salida).write_text("\n".join(L) + "\n", encoding="utf-8")
    C.escribir(Path(a.salida).with_suffix(".json"), res)
    print("\n".join(L))


if __name__ == "__main__":
    main()
