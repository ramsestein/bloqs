#!/usr/bin/env python3
"""Compara BLOQ con la fusión de pesos: los mismos bloques, sumados a los pesos del ancla en UN modelo estático, sin enrutador.

Con τᵢ = bloqueᵢ − ancla (las FFN del tramo), el modelo fusionado es θ = ancla + λ·M, con M según el método:
  ta    task arithmetic (Ilharco et al., 2022): M = Σ τᵢ
  ties  TIES (Yadav et al., 2023): de cada τᵢ se queda la fracción --ties-k de mayor magnitud (por tensor), se elige el signo de la
        suma, y M es la media de las entradas que tienen ese signo
  dare  DARE (Yu et al., 2023) con task arithmetic: de cada τᵢ se tira al azar la fracción --dare-p y el resto se multiplica por
        1/(1 − p); M = Σ
λ se elige en la validación (como k, w y τ en calibrar.py) y con ella se mide en las tareas.

Con --rutas (el eval/bloq.json de evaluar.py con un BLOQ): «enrutada en pesos». Cada pregunta usa los bloques y pesos que eligió el
enrutador del BLOQ, pero sumados a los pesos del ancla (θ = ancla + Σ wᵢ τᵢ) en vez de mezclar las salidas de las FFN. Mide si
importa dónde se mezcla, con las mismas decisiones del enrutador.

-> SALIDA/fusion.json (rejilla de validación, elegidos, tiempos) y SALIDA/eval/<método>.json (el formato de evaluar.py: se compara
   pregunta a pregunta con el BLOQ y el ancla con comparar.py)

Ejemplo:
  python fusionar.py --expertos expertos/* --validacion tareas/fase1_validacion.jsonl \\
      --tarea tareas/fase1_test.jsonl tareas/fase1_rag.jsonl tareas/bench.jsonl --rutas eval/bloq.json --salida comparar/fusion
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

LAMBDAS = {"ta": "0.05,0.09,0.15,0.2,0.3,0.4,0.6,1.0", "ties": "0.3,0.5,0.7,1.0,1.3,1.6,2.0", "dare": "0.05,0.09,0.15,0.2,0.3,0.4,0.6,1.0"}
NOMBRES = {"ta": "task arithmetic", "ties": "TIES", "dare": "DARE + task arithmetic", "pesos_enrutada": "enrutada en pesos"}


def semilla(clave):
    return int(C.sha(clave)[:8], 16)


def m_ties(torch, T, k):
    """T [N, ...] fp32 -> M (la media de las entradas que coinciden con el signo elegido, tras quedarse con la fracción k de cada τ)."""
    f = T.reshape(T.shape[0], -1)
    keep = max(1, int(round(k * f.shape[1])))
    tt = torch.empty_like(f)
    for i in range(f.shape[0]):
        a = f[i].abs()
        thr = torch.topk(a, keep, sorted=False).values.min()
        tt[i] = torch.where(a >= thr, f[i], torch.zeros_like(f[i]))
    signo = torch.sign(tt.sum(0))
    acuerdo = (torch.sign(tt) == signo) & (tt != 0)
    M = (tt * acuerdo).sum(0) / acuerdo.sum(0).clamp(min=1)
    return M.reshape(T.shape[1:])


def m_dare(torch, T, p, clave):
    g = torch.Generator(device=T.device).manual_seed(semilla(clave))
    M = torch.zeros(T.shape[1:], dtype=T.dtype, device=T.device)
    for i in range(T.shape[0]):
        M += T[i] * (torch.rand(T.shape[1:], generator=g, device=T.device) >= p)
    return M / (1.0 - p)


class Fusion:
    """El ancla (un Qwen3 normal) con las FFN del tramo intercambiables: la original, ancla + λ·M de un método o ancla + Σ wᵢ τᵢ."""

    def __init__(self, torch, a):
        from safetensors import safe_open
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        fichas, rutas = zip(*[C.leer_experto(d) for d in a.expertos])
        ancla_f, self.tramo = C.comprobar_compatibles(list(fichas))
        self.ancla = a.ancla or ancla_f
        self.nombres = [f["nombre"] for f in fichas]
        self.fichas = list(fichas)
        cuda = torch.cuda.is_available()
        self.m = AutoModelForCausalLM.from_pretrained(self.ancla, dtype=torch.bfloat16 if cuda else torch.float32,
                                                      device_map="auto" if cuda else None).eval()
        for q in self.m.parameters():
            q.requires_grad_(False)
        self.tok = AutoTokenizer.from_pretrained(self.ancla)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.g = [safe_open(str(p), framework="pt") for p in rutas]
        self.fmt = [f["pesos"].get("claves", "bloq") for f in fichas]
        lo, hi = self.tramo
        self.claves = [(l, pr) for l in range(lo, hi) for pr in C.PROYECCIONES]
        self.base = {c: self.w(c).detach().clone() for c in self.claves}
        self.M = {}

    def w(self, c):
        return getattr(self.m.model.layers[c[0]].mlp, c[1]).weight

    def tau(self, c, i):
        """τᵢ de un tensor (fp32, en el dispositivo del peso)."""
        W = self.w(c)
        return self.g[i].get_tensor(C.clave_experto(self.fmt[i], c[0], c[1])).to(W.device, self.torch.float32) - self.base[c].float()

    def preparar(self, metodos, ties_k, dare_p):
        torch = self.torch
        t0 = time.time()
        for me in metodos:
            self.M[me] = {}
        with torch.no_grad():
            for c in self.claves:
                T = torch.stack([self.tau(c, i) for i in range(len(self.nombres))])
                for me in metodos:
                    M = T.sum(0) if me == "ta" else m_ties(torch, T, ties_k) if me == "ties" else m_dare(torch, T, dare_p, f"dare:{c[0]}:{c[1]}")
                    self.M[me][c] = M.to(self.base[c].dtype)
                del T
        C.log(f"fusiones preparadas ({', '.join(metodos)}; {time.time() - t0:.0f} s)")

    def poner(self, metodo=None, lam=0.0, pesos=None):
        """metodo y λ: ancla + λ·M; pesos {i: w}: ancla + Σ wᵢ τᵢ; nada: el ancla."""
        torch = self.torch
        with torch.no_grad():
            for c in self.claves:
                W = self.w(c)
                if metodo:
                    W.copy_((self.base[c].float() + lam * self.M[metodo][c].float()).to(W.dtype))
                elif pesos:
                    x = self.base[c].float()
                    for i, wi in pesos.items():
                        x = x + wi * self.tau(c, i)
                    W.copy_(x.to(W.dtype))
                else:
                    W.copy_(self.base[c])

    def puntuar(self, items, tokens_lote):
        return C.puntuar(self.torch, self.m, self.tok, items, tokens_lote)


def acierto(z, items):
    return float(100 * (z.argmax(1) == np.array([it["respuesta"] for it in items])).mean())


def guardar_eval(f, nombre, items, z, tareas, segundos, gpu, **mas):
    el = z.argmax(1).astype(int).tolist()
    out = {"modelo": nombre, **mas, "tareas": [{"archivo": t, "sha256": C.sha_archivo(t)} for t in tareas], "gpu": gpu, "segundos": round(segundos, 1),
           "resumen": E.resumen(el, items), "items": [E._meta(it) for it in items], "eleccion": el}
    C.escribir(f, out)
    C.log(f"{nombre}: acierto {out['resumen']['todo']['acierto']} % en {len(items)} preguntas ({segundos / 60:.1f} min) -> {f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expertos", nargs="+", required=True, help="carpetas de expertos (con experto.json)")
    ap.add_argument("--ancla", default=None, help="por defecto, la de los expertos (o una carpeta local con ella)")
    ap.add_argument("--validacion", required=True, help="tarea jsonl con la que se elige λ")
    ap.add_argument("--tarea", nargs="+", required=True, help="tareas jsonl en las que se mide con la λ elegida")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--metodos", default="ta,ties,dare")
    for me in LAMBDAS:
        ap.add_argument(f"--lambdas-{me}", default=LAMBDAS[me])
    ap.add_argument("--ties-k", type=float, default=0.2, help="fracción de cada τ que se queda TIES (la de mayor magnitud)")
    ap.add_argument("--dare-p", type=float, default=0.9, help="fracción de cada τ que tira DARE")
    ap.add_argument("--rutas", default=None, help="eval/bloq.json de evaluar.py con un BLOQ: la variante enrutada en pesos")
    ap.add_argument("--tokens-lote", type=int, default=16384)
    a = ap.parse_args()
    import torch
    t0 = time.time()
    S = Path(a.salida)
    estado = C.leer(S / "fusion.json") or {"rejilla": {}, "elegidos": {}, "segundos": {}}
    metodos = [x for x in a.metodos.split(",") if x]
    for me in metodos:
        if me not in LAMBDAS:
            ap.error(f"método desconocido: {me}")
    pendientes = [me for me in metodos if not (S / "eval" / f"{me}.json").exists()]
    rutas_pend = a.rutas and not (S / "eval" / "pesos_enrutada.json").exists()
    if not pendientes and not rutas_pend:
        C.log("fusionar: ya está todo"); return
    F = Fusion(torch, a)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    val = C.leer_tarea(a.validacion)
    items = [it for f in a.tarea for it in C.leer_tarea(f)]
    C.log(f"{F.ancla} + {len(F.nombres)} bloques en el tramo {F.tramo}; validación {len(val)}, tareas {len(items)} preguntas")
    estado.update({"ancla": F.ancla, "tramo": F.tramo, "expertos": [{"nombre": f["nombre"], "sha256": f["pesos"]["sha256"]} for f in F.fichas],
                   "validacion": {"archivo": str(a.validacion), "sha256": C.sha_archivo(a.validacion), "n": len(val)},
                   "ties_k": a.ties_k, "dare_p": a.dare_p, "gpu": gpu})
    if pendientes:
        F.preparar(pendientes, a.ties_k, a.dare_p)
        if "ancla" not in estado["rejilla"]:
            F.poner()
            estado["rejilla"]["ancla"] = [{"lambda": 0.0, "acierto": round(acierto(F.puntuar(val, a.tokens_lote), val), 2)}]
            C.log(f"validación, ancla: {estado['rejilla']['ancla'][0]['acierto']:.2f} %")
        for me in pendientes:
            t_ = time.time()
            rej = []
            for lam in [float(x) for x in getattr(a, f"lambdas_{me}").split(",") if x]:
                F.poner(me, lam)
                rej.append({"lambda": lam, "acierto": round(acierto(F.puntuar(val, a.tokens_lote), val), 2)})
                C.log(f"  {me} λ={lam}: {rej[-1]['acierto']:.2f} %")
            mejor = max(rej, key=lambda r: (r["acierto"], -r["lambda"]))
            estado["rejilla"][me], estado["elegidos"][me] = rej, mejor
            F.poner(me, mejor["lambda"])
            z = F.puntuar(items, a.tokens_lote)
            estado["segundos"][me] = round(time.time() - t_, 1)
            guardar_eval(S / "eval" / f"{me}.json", f"fusion:{me}", items, z, a.tarea, time.time() - t_, gpu, metodo=NOMBRES[me], **{"lambda": mejor["lambda"]})
            C.escribir(S / "fusion.json", estado)
        F.M.clear()
    if rutas_pend:
        t_ = time.time()
        R = C.leer(a.rutas)
        if not R or not R.get("pesos"):
            raise SystemExit(f"{a.rutas}: sin los pesos del enrutador (hace falta el eval de un BLOQ con su enrutador)")
        idx = {n: F.nombres.index(n) for n in R["expertos"] if n in F.nombres}
        por_grupo = {m["grupo"]: w for m, w in zip(R["items"], R["pesos"])}
        falta = [it for it in items if it.get("grupo") not in por_grupo]
        if falta:
            raise SystemExit(f"{a.rutas}: {len(falta)} preguntas de las tareas sin decisión del enrutador (¿otras tareas?)")
        grupos = {}
        for r, it in enumerate(items):
            w = {idx[n]: float(v) for n, v in zip(R["expertos"], por_grupo[it["grupo"]]) if v and n in idx}
            grupos.setdefault(tuple(sorted(w.items())), []).append(r)
        z = np.zeros((len(items), 5), np.float32)
        for clave, filas in grupos.items():
            F.poner(pesos=dict(clave))
            z[filas] = F.puntuar([items[r] for r in filas], a.tokens_lote)
        F.poner()
        estado["segundos"]["pesos_enrutada"] = round(time.time() - t_, 1)
        estado["pesos_enrutada"] = {"rutas": str(a.rutas), "router": R.get("router"), "combinaciones": len(grupos)}
        guardar_eval(S / "eval" / "pesos_enrutada.json", "fusion:pesos_enrutada", items, z, a.tarea, time.time() - t_, gpu,
                     metodo=NOMBRES["pesos_enrutada"], router=R.get("router"))
    estado["segundos"]["total_ultima"] = round(time.time() - t0)
    C.escribir(S / "fusion.json", estado)
    C.log(f"fusionar: hecho en {(time.time() - t0) / 60:.1f} min -> {S}")


if __name__ == "__main__":
    main()
