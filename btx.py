#!/usr/bin/env python3
"""Compara BLOQ con BTX (Branch-Train-MiX, Sukhbaatar et al., 2024): los mismos bloques juntados en una mezcla de expertos con un
enrutador POR TOKEN entrenado con los textos de todas las áreas a la vez.

En cada capa del tramo, el FFN pasa a ser una mezcla de expertos: el FFN del ancla y los N bloques (N + 1 expertos), con un
enrutador lineal por capa que elige los --k mejores de cada token y los mezcla con el softmax de sus logits (como Mixtral y BTX).
La atención y el resto son los del ancla, que ya son los mismos para todos los bloques (BTX los promedia; aquí no hace falta).

Versión «solo enrutador»: los expertos y el ancla quedan congelados y solo se entrenan los enrutadores (~(N + 1) × hidden por capa).
El artículo, además, afina todo el modelo. Pérdida: entropía cruzada del texto + --aux × la de equilibrio de carga de Switch
(Fedus et al., 2021). Se queda con los enrutadores del paso con más acierto en la validación (como BLOQ elige k, w y τ).

Lo que BTX necesita y BLOQ no: los textos de TODAS las áreas en el mismo sitio.

Datos (--datos): una carpeta por bloque, con el mismo nombre que el bloque, con texto.npy (ventanas tokenizadas con el tokenizador
del ancla: uint32 [n, largo + 1], las mismas con las que se entrenó el bloque) y, si está, apartado.npy (ventanas que no se
entrenan: la NLL y el uso de los expertos por área se miden en ellas).

Etapas:
  entrenar   -> SALIDA/enrutadores.safetensors (los del mejor paso en validación) y SALIDA/btx.json (curva, validación, coste)
             (reanuda desde SALIDA/estado/ si se corta)
  evaluar    -> SALIDA/eval/btx.json (el formato de evaluar.py, comparable pregunta a pregunta) y, en btx.json, la NLL y el uso de
             los expertos por área en el texto apartado
  todo       las dos

Ejemplo:
  python btx.py todo --expertos expertos/* --datos datos_areas/ --validacion tareas/fase1_validacion.jsonl \\
      --tarea tareas/fase1_test.jsonl tareas/fase1_rag.jsonl tareas/bench.jsonl --salida comparar/btx
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bloqs import comun as C  # noqa: E402
import evaluar as E  # noqa: E402


def capa_moe(torch):
    nn = torch.nn

    class MoE(nn.Module):
        """FFN de una capa del tramo como mezcla de expertos: [ancla] + bloques, top-k por token (softmax de los k logits)."""

        def __init__(self, base, k, con_ancla=True):
            super().__init__()
            self.base = base                          # el BloqMLP del BLOQ: base.ancla(x) y base.expertos[i](x)
            self.con_ancla, self.k = con_ancla, k
            self.n = len(base.expertos) + int(con_ancla)
            self.router = nn.Linear(base.hidden_size, self.n, bias=False, dtype=torch.float32, device=base.gate_proj.weight.device)
            self.aux = None
            self.uso = None                           # si es un tensor [n], se le suman los tokens que van primero a cada experto

        def experto(self, j):
            if self.con_ancla:
                return self.base.ancla if j == 0 else self.base.expertos[j - 1]
            return self.base.expertos[j]

        def forward(self, x):
            forma = x.shape
            h = x.reshape(-1, forma[-1])
            with torch.autocast(device_type=h.device.type, enabled=False):
                lg = nn.functional.linear(h.float(), self.router.weight)
            tv, ti = lg.topk(self.k, dim=-1)
            g = tv.softmax(-1)
            y = torch.zeros(h.shape, dtype=torch.float32, device=h.device)
            for j in range(self.n):
                fila, col = (ti == j).nonzero(as_tuple=True)
                if fila.numel():
                    y = y.index_add(0, fila, self.experto(j)(h[fila]).float() * g[fila, col, None])
            if torch.is_grad_enabled():
                f = nn.functional.one_hot(ti, self.n).sum(1).float().mean(0) / self.k
                self.aux = self.n * (f * lg.softmax(-1).mean(0)).sum()
            if self.uso is not None:
                self.uso += torch.bincount(ti[:, 0], minlength=self.n).to(self.uso.device, self.uso.dtype)
            return y.to(x.dtype).reshape(forma)
    return MoE


class BTX:
    def __init__(self, torch, a):
        self.torch = torch
        self.m, self.tok, self.fichas = C.cargar_bloq(torch, a.ancla, a.expertos)
        self.m.bloq_ancla()                           # el enrutador por evidencia del BLOQ no actúa: decide el de cada capa
        self.nombres = (["ancla"] if not a.sin_ancla else []) + self.m.bloq_nombres
        lo, hi = self.fichas[0]["tramo"]
        self.capas = list(range(lo, hi))
        MoE = capa_moe(torch)
        g = torch.Generator().manual_seed(int(C.rng("bloq:btx").integers(1 << 30)))
        self.moe = []
        for l in self.capas:
            mo = MoE(self.m.model.layers[l].mlp, a.k, not a.sin_ancla)
            with torch.no_grad():
                mo.router.weight.copy_(torch.randn(mo.router.weight.shape, generator=g) * (a.init / mo.router.weight.shape[1] ** 0.5))
            self.m.model.layers[l].mlp = mo
            self.moe.append(mo)
        self.params = [mo.router.weight for mo in self.moe]
        for q in self.params:
            q.requires_grad_(True)
        self.dev = next(self.m.parameters()).device
        self.W = self.m.lm_head.weight

    def routers(self):
        return {f"layers.{l}.router.weight": mo.router.weight.detach().float().contiguous().cpu() for l, mo in zip(self.capas, self.moe)}

    def cargar_routers(self, d):
        with self.torch.no_grad():
            for l, mo in zip(self.capas, self.moe):
                mo.router.weight.copy_(d[f"layers.{l}.router.weight"].to(mo.router.weight.device))

    def ocultos(self, x):
        return self.m.model(input_ids=x, use_cache=False).last_hidden_state

    def aux(self):
        v = [mo.aux for mo in self.moe if mo.aux is not None]
        for mo in self.moe:
            mo.aux = None
        return sum(v) / len(v) if v else None

    def nll(self, v, lote=4):
        """NLL media por token de unas ventanas, y el uso de cada experto (primero de su top-k), sumado en todas las capas."""
        torch = self.torch
        CE = ce_trozos(torch)
        for mo in self.moe:
            mo.uso = torch.zeros(len(self.nombres), dtype=torch.float64)
        tot = n = 0.0
        with torch.no_grad():
            for i in range(0, len(v), lote):
                w = torch.tensor(np.asarray(v[i:i + lote]).astype(np.int64), device=self.dev)
                h = self.ocultos(w[:, :-1])
                tot += float(CE.apply(h.reshape(-1, h.shape[-1]), self.W, w[:, 1:].reshape(-1), 1024))
                n += w[:, 1:].numel()
        uso = sum(mo.uso for mo in self.moe)
        for mo in self.moe:
            mo.uso = None
        return tot / max(1, n), (uso / max(1, float(uso.sum()))).tolist()


def ce_trozos(torch):
    class CE(torch.autograd.Function):
        """Σ entropía cruzada de h [T, d] con la cabeza W [V, d] (congelada), por trozos: no guarda los logits."""

        @staticmethod
        def forward(ctx, h, W, y, trozo):
            tot = h.new_zeros((), dtype=torch.float32)
            for i in range(0, h.shape[0], trozo):
                z = torch.nn.functional.linear(h[i:i + trozo].to(W.dtype), W).float()
                tot = tot + (torch.logsumexp(z, -1) - z.gather(-1, y[i:i + trozo, None])[:, 0]).sum()
            ctx.save_for_backward(h, W, y)
            ctx.trozo = trozo
            return tot

        @staticmethod
        def backward(ctx, g):
            h, W, y = ctx.saved_tensors
            gh = torch.empty_like(h)
            for i in range(0, h.shape[0], ctx.trozo):
                z = torch.nn.functional.linear(h[i:i + ctx.trozo].to(W.dtype), W).float()
                p = torch.softmax(z, -1)
                p[torch.arange(p.shape[0], device=p.device), y[i:i + ctx.trozo]] -= 1.0
                gh[i:i + ctx.trozo] = (g * (p.to(W.dtype) @ W)).to(h.dtype)
            return gh, None, None, None
    return CE


def leer_datos(a, nombres):
    """{nombre: (texto, apartado o None)} de cada bloque (memmap)."""
    out = {}
    for n in nombres:
        d = Path(a.datos) / n
        if not (d / "texto.npy").exists():
            raise SystemExit(f"falta {d / 'texto.npy'} (las ventanas del bloque {n})")
        tx = np.load(d / "texto.npy", mmap_mode="r")
        ap = np.load(d / "apartado.npy", mmap_mode="r") if (d / "apartado.npy").exists() else None
        out[n] = (tx, ap)
    largos = {v[0].shape[1] for v in out.values()}
    if len(largos) != 1:
        raise SystemExit(f"ventanas de largos distintos: {sorted(largos)}")
    return out


class Orden:
    """Qué ventanas lee cada paso, sin estado (para reanudar): las áreas por turnos y, en cada área, su propia permutación."""

    def __init__(self, datos, B):
        self.nombres, self.B = list(datos), B
        self.n = {k: len(v[0]) for k, v in datos.items()}
        self.perm = {k: C.rng(f"bloq:btx:{k}").permutation(self.n[k]) for k in self.nombres}

    def paso(self, s):
        out = []
        for j in range(s * self.B, (s + 1) * self.B):
            k = self.nombres[j % len(self.nombres)]
            out.append((k, int(self.perm[k][(j // len(self.nombres)) % self.n[k]])))
        return out


def tasa(base, s, warm, fin, final=0.1):
    if s < warm:
        return base * (s + 1) / warm
    return base * (1 - (1 - final) * (s - warm) / max(1, fin - warm))


def acierto_val(torch, B, val, tokens_lote):
    B.m.eval()
    z = C.puntuar(torch, B.m, B.tok, val, tokens_lote)
    B.m.train()
    return float(100 * (z.argmax(1) == np.array([it["respuesta"] for it in val])).mean())


def cmd_entrenar(a):
    """-> el BTX en memoria (para evaluar sin volver a cargarlo), o None si ya estaba entrenado."""
    import torch
    from safetensors.torch import save_file
    S = Path(a.salida)
    if (S / "enrutadores.safetensors").exists() and (C.leer(S / "btx.json") or {}).get("entrenado"):
        C.log("entrenar: ya está"); return None
    t0 = time.time()
    S.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    B = BTX(torch, a)
    datos = leer_datos(a, B.m.bloq_nombres)
    val = C.leer_tarea(a.validacion)
    L = next(iter(datos.values()))[0].shape[1] - 1
    pasos = max(1, int(a.tokens) // (a.por_paso * L))
    orden = Orden(datos, a.por_paso)
    opt = torch.optim.AdamW(B.params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    CE = ce_trozos(torch)
    B.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    B.m.train()
    info = C.leer(S / "btx.json") or {}
    info.update({"ancla": B.fichas[0]["ancla"], "tramo": B.fichas[0]["tramo"], "expertos": B.nombres, "k": a.k, "aux": a.aux, "lr": a.lr,
                 "init": a.init, "pasos": pasos, "por_paso": a.por_paso, "largo": L, "tokens": pasos * a.por_paso * L,
                 "parametros_entrenables": int(sum(q.numel() for q in B.params)),
                 "ventanas_por_area": {k: int(len(v[0])) for k, v in datos.items()},
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    curva, hist = info.get("curva", []), info.get("validacion", [])
    s0, mejor = 0, info.get("mejor")
    est = S / "estado"
    if (est / "estado.pt").exists():
        e = torch.load(est / "estado.pt", map_location="cpu", weights_only=False)
        B.cargar_routers(e["routers"])
        opt.load_state_dict(e["opt"])
        s0 = e["paso"]
        info["segundos_previos"] = info.get("segundos", 0)
        C.log(f"reanuda en el paso {s0} de {pasos}")
    else:
        acc = acierto_val(torch, B, val, a.tokens_lote)
        hist = [{"paso": 0, "acierto": round(acc, 2)}]
        C.log(f"validación al empezar (enrutadores al azar): {acc:.2f} %")
    C.log(f"BTX solo enrutador: {len(B.nombres)} expertos ({', '.join(B.nombres)}), top-{a.k}, {info['parametros_entrenables']} parámetros; "
          f"{pasos} pasos de {a.por_paso} ventanas de {L} ({info['tokens'] / 1e6:.1f} M de tokens)")

    def guardar_estado(s):
        est.mkdir(parents=True, exist_ok=True)
        torch.save({"routers": B.routers(), "opt": opt.state_dict(), "paso": s}, est / "estado.pt.tmp")
        os.replace(est / "estado.pt.tmp", est / "estado.pt")
        info.update({"curva": curva, "validacion": hist, "mejor": mejor, "segundos": round(info.get("segundos_previos", 0) + time.time() - t0)})
        C.escribir(S / "btx.json", info)

    t_guardar, tok_vistos, t_tramo = time.time(), 0, time.time()
    for s in range(s0, pasos):
        for gr in opt.param_groups:
            gr["lr"] = tasa(a.lr, s, a.warmup, pasos)
        vs = orden.paso(s)
        ce_t = aux_t = 0.0
        for i in range(0, len(vs), a.micro):
            w = torch.tensor(np.stack([np.asarray(datos[k][0][j]) for k, j in vs[i:i + a.micro]]).astype(np.int64), device=B.dev)
            h = B.ocultos(w[:, :-1])
            ce = CE.apply(h.reshape(-1, h.shape[-1]), B.W, w[:, 1:].reshape(-1), 1024) / w[:, 1:].numel()
            ax = B.aux()
            frac = w.shape[0] / len(vs)
            ((ce + a.aux * ax) * frac).backward()
            ce_t += float(ce) * frac
            aux_t += float(ax) * frac
            tok_vistos += w[:, 1:].numel()
        gn = float(torch.nn.utils.clip_grad_norm_(B.params, 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s % a.curva_cada == 0 or s == pasos - 1:
            v = tok_vistos / max(1e-9, time.time() - t_tramo)
            curva.append({"paso": s, "ce": round(ce_t, 4), "aux": round(aux_t, 4), "norma_grad": round(gn, 3), "tok_s": round(v)})
            C.log(f"paso {s}/{pasos}: CE {ce_t:.4f}, aux {aux_t:.3f}, {v:.0f} tok/s")
            tok_vistos, t_tramo = 0, time.time()
        corte = bool(a.max_min) and time.time() - t0 > 60 * a.max_min and s < pasos - 1
        fin = s == pasos - 1 or corte
        if corte:
            info["cortado"] = {"paso": s + 1, "de": pasos, "max_min": a.max_min}
            C.log(f"se acaba el tiempo de entrenamiento ({a.max_min} min): para en el paso {s + 1} de {pasos}")
        if (s + 1) % a.val_cada == 0 or fin:
            acc = round(acierto_val(torch, B, val, a.tokens_lote), 2)
            hist.append({"paso": s + 1, "acierto": acc})
            if mejor is None or acc > mejor["acierto"]:
                mejor = {"paso": s + 1, "acierto": acc}
                save_file(B.routers(), str(S / "enrutadores.safetensors"))
            C.log(f"validación en el paso {s + 1}: {acc:.2f} % (mejor: {mejor['acierto']:.2f} % en el paso {mejor['paso']})")
            guardar_estado(s + 1)
            t_guardar = time.time()
        elif a.guardar_cada_min and time.time() - t_guardar > 60 * a.guardar_cada_min:
            guardar_estado(s + 1)
            t_guardar = time.time()
        if corte:
            break
    info.update({"curva": curva, "validacion": hist, "mejor": mejor, "entrenado": True,
                 "segundos": round(info.get("segundos_previos", 0) + time.time() - t0)})
    C.escribir(S / "btx.json", info)
    if not (S / "enrutadores.safetensors").exists():
        save_file(B.routers(), str(S / "enrutadores.safetensors"))
    C.log(f"entrenado: mejor validación {mejor['acierto']:.2f} % en el paso {mejor['paso']} ({(time.time() - t0) / 60:.1f} min)")
    opt.state.clear()
    B.m.gradient_checkpointing_disable()
    B.m.eval()
    for q in B.params:
        q.grad = None
        q.requires_grad_(False)
    return B


def cmd_evaluar(a, B=None):
    import torch
    from safetensors.torch import load_file
    S = Path(a.salida)
    if (S / "eval" / "btx.json").exists():
        C.log("evaluar: ya está"); return
    t0 = time.time()
    B = B or BTX(torch, a)
    B.cargar_routers(load_file(str(S / "enrutadores.safetensors")))
    B.m.eval()
    items = [it for f in a.tarea for it in C.leer_tarea(f)]
    for mo in B.moe:
        mo.uso = torch.zeros(len(B.nombres), dtype=torch.float64)
    z = C.puntuar(torch, B.m, B.tok, items, a.tokens_lote)
    uso = sum(mo.uso for mo in B.moe)
    for mo in B.moe:
        mo.uso = None
    el = z.argmax(1).astype(int).tolist()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    info = C.leer(S / "btx.json") or {}
    out = {"modelo": "btx:solo_enrutador", "metodo": "BTX (solo enrutador)", "k": a.k, "expertos": B.nombres, "paso": (info.get("mejor") or {}).get("paso"),
           "tareas": [{"archivo": t, "sha256": C.sha_archivo(t)} for t in a.tarea], "gpu": gpu, "segundos": round(time.time() - t0, 1),
           "resumen": E.resumen(el, items), "uso_expertos_pct": dict(zip(B.nombres, np.round(100 * (uso / uso.sum()).numpy(), 2).tolist())),
           "items": [E._meta(it) for it in items], "eleccion": el}
    C.log(f"BTX: acierto {out['resumen']['todo']['acierto']} % en {len(items)} preguntas ({out['segundos'] / 60:.1f} min)")
    # en el texto apartado de cada área: NLL del BTX y del ancla, y a qué experto va cada token
    if a.datos and a.ventanas_apartado:
        datos = leer_datos(a, B.m.bloq_nombres)
        por_area = {}
        for k, (_, ap) in datos.items():
            if ap is None or not len(ap):
                continue
            v = ap[:a.ventanas_apartado]
            nll_b, uso_a = B.nll(v)
            por_area[k] = {"nll_btx": round(nll_b, 4), "uso_pct": dict(zip(B.nombres, [round(100 * x, 1) for x in uso_a])),
                           "propio_pct": round(100 * uso_a[B.nombres.index(k)], 1)}
        orig = [l_.mlp for l_ in (B.m.model.layers[l] for l in B.capas)]
        for l, mo in zip(B.capas, B.moe):                # el ancla sola, con las mismas ventanas
            B.m.model.layers[l].mlp = mo.base
        CE = ce_trozos(torch)
        with torch.no_grad():
            for k, (_, ap) in datos.items():
                if k in por_area:
                    v = ap[:a.ventanas_apartado]
                    tot = n = 0.0
                    for i in range(0, len(v), 4):
                        w = torch.tensor(np.asarray(v[i:i + 4]).astype(np.int64), device=B.dev)
                        h = B.ocultos(w[:, :-1])
                        tot += float(CE.apply(h.reshape(-1, h.shape[-1]), B.W, w[:, 1:].reshape(-1), 1024))
                        n += w[:, 1:].numel()
                    por_area[k]["nll_ancla"] = round(tot / max(1, n), 4)
        for l, mo in zip(B.capas, orig):
            B.m.model.layers[l].mlp = mo
        info["apartado"] = {"ventanas_por_area": a.ventanas_apartado, "por_area": por_area}
        out["apartado"] = info["apartado"]
        C.log("texto apartado: " + "; ".join(f"{k} NLL {v['nll_btx']} (ancla {v.get('nll_ancla')}), propio {v['propio_pct']} %" for k, v in por_area.items()))
    info["eval_segundos"] = round(time.time() - t0)
    C.escribir(S / "btx.json", info)
    C.escribir(S / "eval" / "btx.json", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapa", choices=("entrenar", "evaluar", "todo"))
    ap.add_argument("--expertos", nargs="+", required=True, help="carpetas de expertos (con experto.json)")
    ap.add_argument("--ancla", default=None)
    ap.add_argument("--datos", default=None, help="carpeta con una subcarpeta por bloque (texto.npy y apartado.npy)")
    ap.add_argument("--validacion", required=True, help="tarea jsonl para elegir el mejor paso")
    ap.add_argument("--tarea", nargs="*", default=[], help="tareas jsonl en las que se mide")
    ap.add_argument("--salida", required=True)
    ap.add_argument("--k", type=int, default=2, help="expertos por token (BTX: 2)")
    ap.add_argument("--sin-ancla", action="store_true", help="sin el FFN del ancla entre los expertos (solo los bloques)")
    ap.add_argument("--tokens", type=float, default=40e6, help="tokens de texto de entrenamiento (de todas las áreas, por turnos)")
    ap.add_argument("--por-paso", type=int, default=32, help="ventanas por paso")
    ap.add_argument("--micro", type=int, default=8, help="ventanas por micro-lote")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--aux", type=float, default=0.01, help="peso de la pérdida de equilibrio de carga")
    ap.add_argument("--init", type=float, default=0.1, help="desviación inicial del enrutador × 1/√hidden")
    ap.add_argument("--val-cada", type=int, default=200, help="pasos entre medidas en la validación")
    ap.add_argument("--curva-cada", type=int, default=10)
    ap.add_argument("--guardar-cada-min", type=float, default=15)
    ap.add_argument("--max-min", type=float, default=0, help="minutos de entrenamiento como mucho (0: sin límite); al pasarse, se queda con el mejor paso")
    ap.add_argument("--ventanas-apartado", type=int, default=16, help="ventanas apartadas por área para la NLL y el uso (0: no se mide)")
    ap.add_argument("--tokens-lote", type=int, default=16384)
    a = ap.parse_args()
    B = None
    if a.etapa in ("evaluar", "todo") and not a.tarea:
        ap.error("evaluar necesita --tarea")
    if a.etapa in ("entrenar", "todo"):
        if not a.datos:
            ap.error("entrenar necesita --datos")
        B = cmd_entrenar(a)
    if a.etapa in ("evaluar", "todo"):
        cmd_evaluar(a, B)


if __name__ == "__main__":
    main()
