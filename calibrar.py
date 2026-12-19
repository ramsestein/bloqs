#!/usr/bin/env python3
"""Calibra un BLOQ para una tarea: con los expertos que le des (ya entrenados), busca en preguntas de validación cuántos
activar (k), con qué peso mezclarlos con el ancla (w) y con qué temperatura reparte el enrutador (tau).

  1. Carga el ancla con los expertos (carpetas con experto.json, tal cual las deja entrenar_experto.py).
  2. Mide la evidencia de cada pregunta con cada experto (la misma que usa el modelo empaquetado al generar).
  3. Si las preguntas dicen a qué experto pertenecen («duenos»), elige el tau que más peso da al dueño y mide el oráculo.
  4. Rejilla k × w × tau (alrededor de ese tau) puntuando por letra; se queda con la de más acierto en validación (empates: menos
     expertos activos, luego w más cerca de 0,75). Con --test, mide en él la elegida, el ancla y la de partida (sin reajustar nada).
  -> calibracion.json, que lee empaquetar.py.
  5. Con --tarea y --eval-salida, mide con la elegida (el enrutador por evidencia, igual que el modelo empaquetado) en esas tareas y
     guarda la evaluación pregunta a pregunta en el formato de evaluar.py (con los pesos de cada pregunta): sirve para comparar
     montajes sin empaquetar (comparar.py, fusionar.py --rutas).

Tarea: jsonl con {id, entrada | (pregunta, opciones[, contexto]), respuesta (índice), idioma (en/es)[, duenos: [nombres], grupo]}.

Ejemplo:
  python calibrar.py --expertos expertos/* --validacion tareas/fase1_validacion.jsonl --test tareas/fase1_test.jsonl \\
      --salida calibracion.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bloqs import comun as C  # noqa: E402
import evaluar as E  # noqa: E402

TAUS = tuple(float(x) for x in np.round(np.geomspace(0.003, 30, 25), 5))
PARTIDA = {"tau": 0.09487, "k": 2, "peso": 0.75}           # BLOQ_v0, tal como se midió en la fase 1


def evidencia(torch, m, tok, items, tokens_lote):
    """[n, N]: la evidencia del enrutador del modelo para el prompt de cada pregunta (con el principio de la respuesta)."""
    Q = C.prompts_letra(tok, items)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    dev = next(m.parameters()).device
    ev = np.zeros((len(Q), len(m.bloq_nombres)), np.float64)
    for idx, x, am, _ in C.lotes_izq(torch, Q, tokens_lote, pad):
        ev[idx] = m.bloq_evidencia(x.to(dev), am.to(dev)).numpy()
    return ev


def reparto(m, ev, tau, k, peso):
    import torch
    return m.bloq_reparto(torch.as_tensor(ev), tau, k, peso).numpy()


def elegir_tau(ev, dueno):
    """El tau de la rejilla que da más log-peso medio al dueño. -> (tau, log-peso, % de preguntas con el dueño primero)."""
    def lw(t):
        z = ev / t
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return float(lp[np.arange(len(ev)), dueno].mean())
    mejor = max(((lw(t), t) for t in TAUS), key=lambda x: (x[0], x[1]))
    return mejor[1], mejor[0], float(100 * (ev.argmax(1) == dueno).mean())


def acierto(z, items):
    resp = np.array([it["respuesta"] for it in items])
    return float(100 * (z.argmax(1) == resp).mean())


def ic_dif(a, b, B=2000, semilla=0):
    """Diferencia de acierto (a − b, puntos) pareada por pregunta e IC 95 % por remuestreo."""
    d = (np.asarray(a, float) - np.asarray(b, float)) * 100
    r = np.random.default_rng(semilla)
    bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(B)]
    return [round(float(d.mean()), 2), round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)]


def por_grupo(z, items):
    resp = np.array([it["respuesta"] for it in items])
    ok = z.argmax(1) == resp
    g = {}
    for i, it in enumerate(items):
        for clave in {f"idioma:{it['idioma']}", f"grupo:{it.get('grupo', '-').split('|')[0]}"}:
            g.setdefault(clave, []).append(ok[i])
    return {k: {"n": len(v), "acierto": round(float(100 * np.mean(v)), 2)} for k, v in sorted(g.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expertos", nargs="+", required=True, help="carpetas de expertos (con experto.json)")
    ap.add_argument("--ancla", default=None, help="por defecto, la de los expertos (o una carpeta local con ella)")
    ap.add_argument("--validacion", required=True, help="tarea jsonl con la que se calibra")
    ap.add_argument("--test", default=None, help="tarea jsonl en la que solo se mide (opcional)")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--ks", default="1,2,3")
    ap.add_argument("--pesos", default="0.5,0.75,1.0")
    ap.add_argument("--taus", default="", help="lista de tau a probar; por defecto, el elegido por los dueños (o el de partida) × 0,5, 1 y 2")
    ap.add_argument("--max-items", type=int, default=0, help="validación como mucho de tantas preguntas (barajadas con semilla fija)")
    ap.add_argument("--tokens-lote", type=int, default=16384)
    ap.add_argument("--comprobar-sha", action="store_true")
    ap.add_argument("--tarea", nargs="*", default=[], help="tareas jsonl en las que medir la elegida pregunta a pregunta (con --eval-salida)")
    ap.add_argument("--eval-salida", default=None, help="la evaluación de --tarea, en el formato de evaluar.py")
    a = ap.parse_args()
    if bool(a.tarea) != bool(a.eval_salida):
        ap.error("--tarea y --eval-salida van juntas")
    import torch
    t0 = time.time()
    m, tok, fichas = C.cargar_bloq(torch, a.ancla, a.expertos, comprobar_sha=a.comprobar_sha)
    nombres = m.bloq_nombres
    N = len(nombres)
    val = C.leer_tarea(a.validacion)
    if a.max_items and len(val) > a.max_items:
        val = [val[i] for i in sorted(C.rng("bloq:calibrar").permutation(len(val))[:a.max_items].tolist())]
    C.log(f"validación: {len(val)} preguntas; {N} expertos: {', '.join(nombres)}")
    ev = evidencia(torch, m, tok, val, a.tokens_lote)
    C.log(f"evidencia medida ({time.time() - t0:.0f} s)")
    con_dueno = [i for i, it in enumerate(val) if any(d in nombres for d in it.get("duenos") or [])]
    info_tau, tau0 = None, PARTIDA["tau"]
    if len(con_dueno) >= 20:
        dueno = np.array([nombres.index(next(d for d in val[i]["duenos"] if d in nombres)) for i in con_dueno])
        tau0, lw, primero = elegir_tau(ev[con_dueno], dueno)
        por_exp = {n: round(float(100 * (ev[con_dueno][dueno == j].argmax(1) == j).mean()), 1) if (dueno == j).any() else None for j, n in enumerate(nombres)}
        info_tau = {"tau": tau0, "log_peso_dueno": round(lw, 4), "dueno_primero_pct": round(primero, 1), "dueno_primero_por_experto": por_exp, "n": len(con_dueno)}
        C.log(f"tau por los dueños: {tau0} (el dueño sale primero en el {primero:.1f} % de {len(con_dueno)} preguntas)")
    taus = [float(x) for x in a.taus.split(",") if x] or sorted({round(tau0 * f, 5) for f in (0.5, 1.0, 2.0)})
    ks = [int(x) for x in a.ks.split(",") if x]
    pesos = [float(x) for x in a.pesos.split(",") if x]
    resultados, zs = [], {}

    def medir(nombre, W, **conf):
        t_ = time.time()
        z = C.puntuar(torch, m, tok, val, a.tokens_lote, pesos=W)
        zs[nombre] = z
        r = {"nombre": nombre, **conf, "acierto": round(acierto(z, val), 2), "segundos": round(time.time() - t_, 1)}
        if W is not None and W.any():
            r["uso_por_experto_pct"] = {n: round(float(100 * (W[:, j] > 0).mean()), 1) for j, n in enumerate(nombres)}
        resultados.append(r)
        C.log(f"  {nombre}: {r['acierto']:.2f} % ({r['segundos']:.0f} s)")
        return r

    medir("ancla", np.zeros((len(val), N), np.float32), k=0, peso=0.0, tau=None)
    if len(con_dueno) == len(val):
        Wo = np.zeros((len(val), N), np.float32)
        for r_, it in enumerate(val):
            ds = [d for d in it["duenos"] if d in nombres]
            for d in ds:
                Wo[r_, nombres.index(d)] = PARTIDA["peso"] / len(ds)
        medir("oraculo", Wo, k=None, peso=PARTIDA["peso"], tau=None)
    for k in ks:
        for w in pesos:
            for t in (taus[:1] if k == 1 else taus):
                medir(f"k{k}_w{w}_tau{t}", reparto(m, ev, t, k, w), k=k, peso=w, tau=t)
    cand = [r for r in resultados if r["k"]]
    elegido = max(cand, key=lambda r: (r["acierto"], -r["k"], -abs(r["peso"] - 0.75)))
    base = next(r for r in resultados if r["nombre"] == "ancla")
    resp = np.array([it["respuesta"] for it in val])
    elegido["vs_ancla"] = ic_dif(zs[elegido["nombre"]].argmax(1) == resp, zs["ancla"].argmax(1) == resp)
    C.log(f"elegido: k={elegido['k']}, peso={elegido['peso']}, tau={elegido['tau']}: {elegido['acierto']:.2f} % "
          f"(ancla {base['acierto']:.2f} %; diferencia {elegido['vs_ancla']})")
    out = {"formato": C.FORMATO_CALIBRACION, "fecha": time.strftime("%Y-%m-%d"), "ancla": fichas[0]["ancla"], "tramo": fichas[0]["tramo"],
           "expertos": [{"nombre": f["nombre"], "sha256": f["pesos"]["sha256"]} for f in fichas],
           "router": {"modo": "evidencia", "tau": elegido["tau"] if elegido["k"] > 1 else (elegido["tau"] or tau0), "k": elegido["k"], "peso": elegido["peso"]},
           "validacion": {"archivo": str(a.validacion), "sha256": C.sha_archivo(a.validacion), "n": len(val), "tau_duenos": info_tau, "rejilla": resultados,
                          "elegido": elegido["nombre"], "por_grupo_elegido": por_grupo(zs[elegido["nombre"]], val)},
           "segundos": round(time.time() - t0)}
    if a.test:
        te = C.leer_tarea(a.test)
        C.log(f"test: {len(te)} preguntas (no se reajusta nada)")
        ev_t = evidencia(torch, m, tok, te, a.tokens_lote)
        r = out["router"]
        sist = {"ancla": np.zeros((len(te), N), np.float32), "elegido": reparto(m, ev_t, r["tau"], r["k"], r["peso"]),
                "partida": reparto(m, ev_t, PARTIDA["tau"], PARTIDA["k"], PARTIDA["peso"])}
        rt = np.array([it["respuesta"] for it in te])
        zt = {s: C.puntuar(torch, m, tok, te, a.tokens_lote, pesos=W) for s, W in sist.items()}
        out["test"] = {"archivo": str(a.test), "sha256": C.sha_archivo(a.test), "n": len(te),
                       **{s: {"acierto": round(acierto(z, te), 2), "por_grupo": por_grupo(z, te)} for s, z in zt.items()},
                       "elegido_vs_ancla": ic_dif(zt["elegido"].argmax(1) == rt, zt["ancla"].argmax(1) == rt),
                       "elegido_vs_partida": ic_dif(zt["elegido"].argmax(1) == rt, zt["partida"].argmax(1) == rt)}
        C.log(f"test: ancla {out['test']['ancla']['acierto']:.2f} %, partida {out['test']['partida']['acierto']:.2f} %, elegido {out['test']['elegido']['acierto']:.2f} %")
    C.escribir(a.salida, out)
    C.log(f"calibración en {a.salida} ({(time.time() - t0) / 60:.1f} min)")
    if a.eval_salida:
        t_ = time.time()
        items = [it for f in a.tarea for it in C.leer_tarea(f)]
        r = out["router"]
        W = reparto(m, evidencia(torch, m, tok, items, a.tokens_lote), r["tau"], r["k"], r["peso"])
        el = C.puntuar(torch, m, tok, items, a.tokens_lote, pesos=W).argmax(1).astype(int).tolist()
        ev = {"modelo": f"BLOQ ({N} bloques, sin empaquetar)", "modo": "router", "router": {k: r[k] for k in ("tau", "k", "peso")},
              "tareas": [{"archivo": f, "sha256": C.sha_archivo(f)} for f in a.tarea],
              "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", "segundos": round(time.time() - t_, 1),
              "resumen": E.resumen(el, items, nombres, W), "items": [E._meta(it) for it in items], "eleccion": el,
              "pesos": np.round(W, 4).tolist(), "expertos": nombres}
        C.escribir(a.eval_salida, ev)
        C.log(f"con la elegida en {len(items)} preguntas: acierto {ev['resumen']['todo']['acierto']} % ({ev['segundos'] / 60:.1f} min) -> {a.eval_salida}")


if __name__ == "__main__":
    main()
