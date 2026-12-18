#!/usr/bin/env python3
"""Entrena UN experto BLOQ: una copia del FFN de las capas del tramo del ancla, afinada con los textos de un dominio.

Receta (la de los 11 expertos de BLOQ_v0, «brazo F» de la fase 1):
  - texto: entropía cruzada en ventanas de LARGO tokens del corpus del dominio (TOKENS únicos, VUELTAS lecturas)
  - preguntas propias: un redactor (LLM) saca de pasajes del corpus preguntas con respuesta literal; CE en la respuesta
  - KL al ancla: en el prompt de las propias, en preguntas de otro dominio («ajenas») y en prompts generales con la respuesta
    del propio ancla; así el experto aprende el dominio sin olvidar lo demás ni cambiar el formato del chat
  - programa WSD: calentamiento, tasa constante y bajada lineal a 0 en el último DECAE de los pasos; AdamW (8 bits si hay
    bitsandbytes), pesos maestros en fp32, recorte de gradiente 1,0

Etapas (cada una deja su resultado en --salida y se salta si ya está; «todo» las encadena):
  datos      corpus (jsonl o jsonl.gz con un campo de texto) -> ventanas tokenizadas, descontaminadas frente a los tests
  preguntas  el redactor sobre pasajes del texto (y del ajeno) -> preguntas.jsonl
  general    prompts generales (de las ajenas) con la respuesta voraz del ancla -> general.jsonl
  entrenar   -> experto/pesos.safetensors + experto/experto.json (los metadatos: ancla, tramo, receta, datos, coste)

Ejemplo (una GPU de 80 GB; con 48 GB añade --checkpoint --micro 2):
  python entrenar_experto.py todo --salida trabajo/cardio --nombre cardiorrespiratorio \\
      --corpus datos/cardio/*.jsonl.gz --ajeno datos/digestivo/*.jsonl.gz --descontaminar tareas/*.jsonl \\
      --descripcion "cardiology, pulmonology, intensive care"
"""
from __future__ import annotations

import argparse
import glob
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bloqs import comun as C  # noqa: E402

VERSION = "1"
PROMPT_REDACTOR = """Read this passage from a medical document.

<passage>
{pasaje}
</passage>

Extract up to 3 specific facts stated in the passage. For each fact give:
- "frase": one sentence of the passage that states the fact, copied exactly, character by character.
- "respuesta": the shortest span of that sentence (1 to 6 words, copied exactly) that carries the fact: a number with its unit, a drug, a gene or protein, a microorganism, a disease, an anatomical structure, a test or a procedure. It must not be the first words of the sentence and it must not be guessable from the rest of the sentence.
- "pregunta": a self-contained question {idioma} whose answer is exactly that span. It must make sense without the passage and must not contain the answer.
- "tipo": one of numero, farmaco, gen_proteina, microorganismo, enfermedad, anatomia, prueba, otro.
Reply only with a JSON list of objects with those four keys. If the passage has no such facts, reply []."""
# instrucciones del chat de entrenamiento: con las dos primeras, la respuesta corta; con las otras, la frase del texto que la contiene
INSTRUCCIONES = (("Answer in a few words.", "corta"), ("Answer briefly.", "corta"), ("Answer the question.", "frase"), ("", "frase"))
PASAJE, MIN_PASAJE, MAX_CHAT, MICRO_CHAT = 1500, 400, 160, 12


def D(a):
    return Path(a.salida)


def plan(a):
    p = C.leer(D(a) / "plan.json")
    if not p:
        raise SystemExit(f"falta {D(a) / 'plan.json'} (etapa datos)")
    return p


# =============================================================================================== 1. datos
def _archivos(patrones):
    out = []
    for p in patrones or []:
        q = Path(p)
        out += sorted(str(x) for x in q.rglob("*.jsonl*")) if q.is_dir() else sorted(glob.glob(p))
    return [f for f in dict.fromkeys(out) if f.endswith((".jsonl", ".jsonl.gz"))]


def _limpiar(t):
    lineas = [" ".join(l.split()) for l in str(t or "").replace("\r", "\n").split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lineas)).strip()


def _documentos(archivos, campo, min_car):
    """Los documentos (sin repetir por fuente+id o por texto), limpios y en un orden fijo por sha256."""
    vistos, out, cortos = set(), [], 0
    for f in archivos:
        for d in C.leer_jsonl(f):
            t = _limpiar(d.get(campo))
            k = (d.get("fuente"), d.get("doc_id")) if d.get("doc_id") is not None else ("texto", C.sha(t))
            if k in vistos:
                continue
            vistos.add(k)
            if len(t) < min_car:
                cortos += 1
                continue
            out.append((C.sha(f"bloq:{k[0]}:{k[1]}"), t))
    out.sort()
    return [t for _, t in out], cortos


def _palabras(t):
    return re.findall(r"\w+", t.lower())


def _ngramas(archivos, n):
    H, cuenta = set(), 0
    for f in archivos:
        for r in C.leer_jsonl(f):
            it = C.item_de(r)
            w = _palabras(it["entrada"])
            H.update(hash(" ".join(w[i:i + n])) for i in range(len(w) - n + 1))
            cuenta += 1
    return H, cuenta


def _contaminado(t, H, n):
    w = _palabras(t)
    return any(hash(" ".join(w[i:i + n])) in H for i in range(len(w) - n + 1))


def _tomar(tok, docs, cuotas, H, n, L):
    """Llena las cuotas de tokens en orden: [(nombre, tokens)] -> {nombre: [textos]}, cuenta de quitados."""
    out, q, tk = {c: [] for c, _ in cuotas}, 0, 0
    quitados = 0
    for t in docs:
        if q >= len(cuotas):
            break
        if H and _contaminado(t, H, n):
            quitados += 1
            continue
        c, cuota = cuotas[q]
        out[c].append(t)
        tk += len(C.ids(tok, t)) + 1
        if tk >= cuota * (L + 1) / L + 2 * (L + 1):
            q, tk = q + 1, 0
    return out, quitados


def _ventanas(tok, textos, L):
    flujo, fin = [], tok.eos_token_id if tok.eos_token_id is not None else 0
    for j in range(0, len(textos), 64):
        for x in tok(textos[j:j + 64], add_special_tokens=False)["input_ids"]:
            flujo += x + [fin]
    n = len(flujo) // (L + 1)
    return np.asarray(flujo[:n * (L + 1)], np.uint32).reshape(n, L + 1)


def cmd_datos(a):
    from transformers import AutoConfig, AutoTokenizer
    S = D(a)
    if (S / "datos" / "info.json").exists():
        C.log("datos: ya está"); return
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(a.ancla)
    lo, hi = (int(x) for x in a.tramo.split("-"))
    if not 0 <= lo < hi <= cfg.num_hidden_layers:
        raise SystemExit(f"el tramo {a.tramo} no cabe en las {cfg.num_hidden_layers} capas de {a.ancla}")
    tok = AutoTokenizer.from_pretrained(a.ancla)
    H, n_items = _ngramas(_archivos(a.descontaminar), a.ngrama)
    if not n_items:
        C.log("aviso: sin --descontaminar; el texto puede contener preguntas de los tests con que se mida el experto")
    fa = _archivos(a.corpus)
    if not fa:
        raise SystemExit("no hay archivos de corpus (--corpus)")
    docs, cortos = _documentos(fa, a.campo, a.min_caracteres)
    tx, quit_ = _tomar(tok, docs, [("apartado", a.apartados), ("texto", a.tokens)], H, a.ngrama, a.largo)
    faj = _archivos(a.ajeno)
    if faj:
        dj, _ = _documentos(faj, a.campo, a.min_caracteres)
        ta, quit_a = _tomar(tok, dj, [("ajeno", a.tokens_ajenos)], H, a.ngrama, a.largo)
    else:
        ta, quit_a = {"ajeno": []}, 0
        C.log("aviso: sin --ajeno; la KL solo se hará en los prompts de las preguntas propias")
    dd = S / "datos"
    dd.mkdir(parents=True, exist_ok=True)
    info = {"version": VERSION, "corpus": fa, "ajeno": faj, "documentos": len(docs), "cortos": cortos, "contaminados": quit_, "contaminados_ajeno": quit_a,
            "items_descontaminacion": n_items, "ngrama": a.ngrama, "archivos": {}}
    for nom, textos in (("texto", tx["texto"]), ("apartado", tx["apartado"]), ("ajeno", ta["ajeno"])):
        W = _ventanas(tok, textos, a.largo)
        if nom == "texto":
            W = W[:max(1, a.tokens // a.largo)]
        np.save(dd / f"{nom}.npy", W)
        info["archivos"][nom] = {"ventanas": int(len(W)), "tokens": int(len(W) * a.largo), "documentos": len(textos)}
    n_tx = info["archivos"]["texto"]["ventanas"]
    if n_tx < 2 * a.por_paso:
        raise SystemExit(f"solo {n_tx} ventanas de texto: no llega a dos pasos de {a.por_paso}")
    if info["archivos"]["texto"]["tokens"] < 0.9 * a.tokens:
        C.log(f"aviso: el corpus solo da {info['archivos']['texto']['tokens'] / 1e6:.2f} M de tokens limpios (se pedían {a.tokens / 1e6:g} M)")
    C.escribir(dd / "info.json", info)
    C.escribir(S / "plan.json", {"version": VERSION, "nombre": a.nombre, "descripcion": a.descripcion, "ancla": a.ancla, "tramo": [lo, hi],
                                 "largo": a.largo, "tokens": a.tokens})
    C.log(f"datos ({time.time() - t0:.0f} s): {n_tx} ventanas de {a.largo} tokens ({info['archivos']['texto']['tokens'] / 1e6:.2f} M), "
          f"{info['archivos']['ajeno']['ventanas']} ajenas; {quit_} documentos quitados por contaminación")


def ventanas(a, nom):
    return np.load(D(a) / "datos" / f"{nom}.npy", mmap_mode="r")


# =============================================================================================== 2. preguntas
def pasaje_de(texto):
    m = re.search(r"[.!?]\s+(?=[A-Z(0-9])", texto)
    i0 = m.end() if m and m.end() < len(texto) // 3 else 0
    t = texto[i0:i0 + PASAJE]
    j = max(t.rfind(". "), t.rfind(".\n"))
    return t[:j + 1] if j > PASAJE // 2 else t


def validar(p, d):
    """(pregunta, motivo): la frase es literal del pasaje, la respuesta está en ella (no al principio, corta) y no en la pregunta."""
    if not isinstance(d, dict) or not all(isinstance(d.get(k), str) for k in ("frase", "respuesta", "pregunta")):
        return None, "mal formado"
    fr, r, q = d["frase"].strip(), d["respuesta"].strip(), d["pregunta"].strip()
    if not fr or fr not in p:
        return None, "frase no literal"
    j = fr.find(r)
    if not r or j < 0:
        return None, "respuesta no está en la frase"
    if j < 8:
        return None, "respuesta al principio de la frase"
    if not 1 <= len(r.split()) <= 8 or len(r) > 80:
        return None, "respuesta larga"
    if r.lower() in q.lower():
        return None, "la pregunta contiene la respuesta"
    return {"pregunta": q, "respuesta": r, "frase": fr}, None


def _json_lista(s):
    import json
    i, j = s.find("["), s.rfind("]")
    if i < 0 or j <= i:
        return []
    try:
        v = json.loads(s[i:j + 1])
        return v if isinstance(v, list) else []
    except json.JSONDecodeError:
        return []


class Generador:
    """vLLM si está instalado; si no, transformers (más lento)."""

    def __init__(self, modelo, memoria=0.85):
        self.modelo, self.memoria, self.llm, self.motor = modelo, memoria, None, None

    def _cargar(self):
        try:
            from vllm import LLM
            self.llm = LLM(model=self.modelo, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=self.memoria, seed=0)
            self.tok, self.motor = self.llm.get_tokenizer(), "vllm"
        except ImportError:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.modelo)
            self.tok.padding_side = "left"
            self.tok.pad_token = self.tok.pad_token or self.tok.eos_token
            dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            self.llm = AutoModelForCausalLM.from_pretrained(self.modelo, dtype=dt, device_map="auto" if torch.cuda.is_available() else None).eval()
            self.motor = "transformers"

    def chat(self, textos, max_tokens):
        if self.llm is None:
            self._cargar()
        ps = []
        for t in textos:
            msg = [{"role": "user", "content": t}]
            try:
                ps.append(self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False))
            except TypeError:
                ps.append(self.tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        return self.textos(ps, max_tokens)

    def textos(self, ps, max_tokens):
        if self.llm is None:
            self._cargar()
        if self.motor == "vllm":
            from vllm import SamplingParams
            return [o.outputs[0].text for o in self.llm.generate(ps, SamplingParams(temperature=0.0, max_tokens=max_tokens))]
        import torch
        out = []
        for j in range(0, len(ps), 8):
            enc = self.tok(ps[j:j + 8], return_tensors="pt", padding=True, add_special_tokens=False).to(self.llm.device)
            with torch.no_grad():
                g = self.llm.generate(**enc, max_new_tokens=max_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id)
            out += [self.tok.decode(g[i, enc["input_ids"].shape[1]:], skip_special_tokens=True) for i in range(g.shape[0])]
        return out


def tareas_redactor(a, tok):
    """Pasajes para el redactor: de ventanas del texto (preguntas propias) y del ajeno (ajenas), en un orden fijo."""
    W, Aj = ventanas(a, "texto"), ventanas(a, "ajeno")
    out = []
    filas_p = C.rng("bloq:pasajes").permutation(len(W))[:a.pasajes].tolist()
    for tipo, M, filas in (("propia", W, filas_p), ("ajena", Aj, list(range(min(len(Aj), a.pasajes_ajenos))))):
        for f in filas:
            p = pasaje_de(tok.decode(np.asarray(M[int(f)]).tolist(), skip_special_tokens=True))
            if len(p) >= MIN_PASAJE:
                out.append({"tipo": tipo, "fila": int(f), "pasaje": p})
    return out


def cmd_preguntas(a):
    from transformers import AutoTokenizer
    P = plan(a)
    dest = D(a) / "gen" / ("preguntas.jsonl" if not a.parte else f"preguntas_{a.parte.replace('/', '_de_')}.jsonl")
    if dest.exists():
        C.log("preguntas: ya está"); return
    tok = AutoTokenizer.from_pretrained(P["ancla"])
    pas = C.parte(tareas_redactor(a, tok), a.parte)
    t0 = time.time()
    g = Generador(a.redactor)
    salidas = g.chat([PROMPT_REDACTOR.format(pasaje=p["pasaje"], idioma=a.idioma_preguntas) for p in pas], 700)
    filas, motivos = [], {}
    for p, s in zip(pas, salidas):
        for d in _json_lista(s):
            q, mal = validar(p["pasaje"], d)
            if mal:
                motivos[mal] = motivos.get(mal, 0) + 1
            else:
                filas.append({**q, "tipo": p["tipo"], "fila": p["fila"]})
    C.escribir_jsonl(dest, filas)
    cuenta = {t: sum(f["tipo"] == t for f in filas) for t in ("propia", "ajena")}
    C.escribir(dest.with_suffix(".json"), {"redactor": a.redactor, "motor": g.motor, "pasajes": len(pas), "preguntas": cuenta, "descartadas": motivos,
                                           "segundos": round(time.time() - t0)})
    C.log(f"preguntas: {len(pas)} pasajes con {g.motor} ({time.time() - t0:.0f} s): {cuenta}; descartadas {motivos}")


def preguntas(a):
    g = D(a) / "gen"
    fs = [g / "preguntas.jsonl"] if (g / "preguntas.jsonl").exists() else sorted(g.glob("preguntas_*_de_*.jsonl"))
    if not fs:
        raise SystemExit("faltan las preguntas (etapa preguntas)")
    return [q for f in fs for q in C.leer_jsonl(f)]


# =============================================================================================== 3. general
def prompts_generales(qs, n):
    """La mitad tipo test (con respuestas de otras preguntas como distractores) y la mitad abiertas."""
    qs = sorted(qs, key=lambda q: C.sha(f"bloq:general:{q['pregunta']}"))[:n]
    resp = list(dict.fromkeys(q["respuesta"] for q in qs))
    norm = lambda t: " ".join(t.lower().split())          # noqa: E731
    out = []
    for i, q in enumerate(qs):
        if i % 2 == 0:
            otras = sorted((r for r in resp if norm(r) != norm(q["respuesta"])), key=lambda r: C.sha(f"bloq:opcion:{q['pregunta']}:{r}"))[:3]
            if len(otras) < 3:
                continue
            ops = sorted([q["respuesta"]] + otras, key=lambda r: C.sha(f"bloq:orden:{q['pregunta']}:{r}"))
            out.append({"tipo": "test", "texto": f"{C.FORMATO_TEST['en']['instruccion']}\n\n{C.entrada('en', q['pregunta'], ops)}"})
        else:
            out.append({"tipo": "abierta", "texto": q["pregunta"]})
    return out


def cmd_general(a):
    from transformers import AutoTokenizer
    P = plan(a)
    dest = D(a) / "gen" / "general.jsonl"
    if dest.exists():
        C.log("general: ya está"); return
    tok = AutoTokenizer.from_pretrained(P["ancla"])
    ps = prompts_generales([q for q in preguntas(a) if q["tipo"] == "ajena"], a.n_general)
    if not ps:
        C.escribir_jsonl(dest, [])
        C.log("general: sin preguntas ajenas, sin prompts generales"); return
    t0 = time.time()
    fin = C.ids_fin(tok)
    cierre = tok.convert_tokens_to_ids("<|im_end|>") if tok.convert_tokens_to_ids("<|im_end|>") in fin else fin[0]
    pids = [C.con_plantilla(tok, p["texto"])[0] for p in ps]
    filas = []
    try:
        from vllm import LLM, SamplingParams
        llm = LLM(model=P["ancla"], dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=0.5, seed=0)
        for tipo, mx in (("test", a.max_test), ("abierta", a.max_abierta)):
            idx = [i for i, p in enumerate(ps) if p["tipo"] == tipo]
            gen = llm.generate([{"prompt_token_ids": pids[i]} for i in idx], SamplingParams(temperature=0.0, max_tokens=mx, stop_token_ids=fin))
            for i, o in zip(idx, gen):
                r = list(o.outputs[0].token_ids)
                if o.outputs[0].finish_reason == "stop" and (not r or r[-1] not in fin):
                    r.append(cierre)
                filas.append({"tipo": tipo, "ids": pids[i] + r, "n_prompt": len(pids[i])})
        motor = "vllm"
    except ImportError:
        import torch
        from transformers import AutoModelForCausalLM
        cuda = torch.cuda.is_available()
        m = AutoModelForCausalLM.from_pretrained(P["ancla"], dtype=torch.bfloat16 if cuda else torch.float32, device_map="auto" if cuda else None).eval()
        pad = tok.pad_token_id if tok.pad_token_id is not None else fin[0]
        for tipo, mx in (("test", a.max_test), ("abierta", a.max_abierta)):
            idx = [i for i, p in enumerate(ps) if p["tipo"] == tipo]
            for j in range(0, len(idx), 16):
                sub = idx[j:j + 16]
                L = max(len(pids[i]) for i in sub)
                x = torch.full((len(sub), L), pad, dtype=torch.long)
                am = torch.zeros((len(sub), L), dtype=torch.long)
                for r_, i in enumerate(sub):
                    x[r_, L - len(pids[i]):] = torch.tensor(pids[i])
                    am[r_, L - len(pids[i]):] = 1
                with torch.no_grad():
                    y = m.generate(input_ids=x.to(m.device), attention_mask=am.to(m.device), max_new_tokens=mx, do_sample=False, eos_token_id=fin, pad_token_id=pad)
                for r_, i in enumerate(sub):
                    nuevo = y[r_, L:].tolist()
                    k = next((k for k, v in enumerate(nuevo) if v in fin), None)
                    filas.append({"tipo": tipo, "ids": pids[i] + (nuevo[:k] + [cierre] if k is not None else nuevo), "n_prompt": len(pids[i])})
        motor = "transformers"
    C.escribir_jsonl(dest, filas)
    C.log(f"general: {len(filas)} prompts con la respuesta del ancla ({motor}, {time.time() - t0:.0f} s)")


# =============================================================================================== 4. entrenar
def secuencias_chat(tok, qs, clave):
    """[(ids, n_prompt)]: pregunta en la plantilla de chat con su respuesta (corta o la frase, según la instrucción) y su cierre."""
    fin = "<|im_end|>" if getattr(tok, "chat_template", None) else "\n"
    out = []
    for q in qs:
        ins, tipo = INSTRUCCIONES[int(C.sha(f"{clave}:{q['pregunta']}")[:8], 16) % len(INSTRUCCIONES)]
        p, _ = C.con_plantilla(tok, f"{ins}\n\n{q['pregunta']}" if ins else q["pregunta"])
        r = C.ids(tok, (q["respuesta"] if tipo == "corta" else q["frase"]) + fin)
        if len(p) + len(r) <= MAX_CHAT:
            out.append((p + r, len(p)))
    return out


def tasa(base, s, warm, s_dec, fin):
    return base * min(1.0, (s + 1) / warm) * (1.0 if s < s_dec else max(0.0, (fin - s) / max(1, fin - s_dec)))


class Orden:
    """Qué lee cada paso, sin estado (para reanudar): ventanas de la vuelta v en una permutación propia; preguntas en ciclos."""

    def __init__(self, n, B, pv):
        self.n, self.B, self.pv, self._p = n, B, pv, {}

    def _perm(self, clave, n):
        if (clave, n) not in self._p:
            self._p[(clave, n)] = C.rng(f"bloq:{clave}").permutation(n)
        return self._p[(clave, n)]

    def ventanas(self, s):
        v, j = divmod(s, self.pv)
        return self._perm(f"texto:{v}", self.n)[j * self.B:(j + 1) * self.B]

    def tomar(self, clave, n, k, s):
        out = []
        for pos in range(s * k, s * k + k) if n else ():
            c, i = divmod(pos, n)
            out.append(int(self._perm(f"{clave}:{c}", n)[i]))
        return out


def _ce_trozos(torch):
    class CE(torch.autograd.Function):
        """Σ entropía cruzada de los estados h [N, d] con la cabeza W [V, d] (congelada), por trozos: no guarda los logits."""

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


class Entreno:
    """El ancla con UN experto (copia de su FFN en el tramo), entrenable; el ancla sola es el maestro de la KL."""

    def __init__(self, torch, P, a):
        from transformers import AutoTokenizer
        from bloqs.modeling_bloq import BloqForCausalLM
        self.torch = torch
        self.cuda = torch.cuda.is_available()
        cfg = C.config_bloq(P["ancla"], P["tramo"], [P["nombre"]])
        dt = torch.bfloat16 if self.cuda else torch.float32
        self.m = C.desde_ancla(BloqForCausalLM, P["ancla"], cfg, dtype=dt, device_map={"": 0} if self.cuda else None)
        self.dev = next(self.m.parameters()).device
        self.tok = AutoTokenizer.from_pretrained(P["ancla"])
        for q in self.m.parameters():
            q.requires_grad_(False)
        self.lo, self.hi = P["tramo"]
        self.params = []
        with torch.no_grad():
            for l in range(self.lo, self.hi):
                mlp = self.m.model.layers[l].mlp
                ex = mlp.expertos[0]
                for pr in C.PROYECCIONES:
                    getattr(ex, pr).weight.copy_(getattr(mlp, pr).weight)      # el experto empieza siendo el ancla
                if not a.maestros_bf16:
                    ex.float()
                for q in ex.parameters():
                    q.requires_grad_(True)
                    self.params.append(q)
        if a.checkpoint:
            self.m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.m.train()
        self.W = self.m.lm_head.weight
        self.CE = _ce_trozos(torch)

    def autocast(self):
        import contextlib
        return self.torch.autocast("cuda", dtype=self.torch.bfloat16) if self.cuda else contextlib.nullcontext()

    def experto(self):
        self.m._bloq.poner(None)
        self.m._bloq.solo = 0

    def ancla(self):
        self.m._bloq.poner(None)

    def ocultos(self, x):
        with self.autocast():
            return self.m.model(input_ids=x, use_cache=False).last_hidden_state

    def perdida_texto(self, w):
        self.experto()
        h = self.ocultos(w[:, :-1])
        return self.CE.apply(h.reshape(-1, h.shape[-1]), self.W, w[:, 1:].reshape(-1), 1024) / max(1, w[:, 1:].numel())

    def perdida_chat(self, lote, propias):
        """(Σ CE en las respuestas propias, Σ KL(ancla ‖ experto) en los prompts de las propias y en todo lo ajeno/general)."""
        torch, F = self.torch, self.torch.nn.functional
        L = max(len(s) for s, _ in lote)
        x = torch.zeros((len(lote), L), dtype=torch.long)
        ce_m = torch.zeros((len(lote), L - 1), dtype=torch.bool)
        kl_m = torch.zeros((len(lote), L - 1), dtype=torch.bool)
        for j, ((s, n_p), pr) in enumerate(zip(lote, propias)):
            x[j, :len(s)] = torch.tensor(s)
            if pr:
                ce_m[j, n_p - 1:len(s) - 1] = True
                kl_m[j, :n_p - 1] = True
            else:
                kl_m[j, :len(s) - 1] = True
        x, ce_m, kl_m = x.to(self.dev), ce_m.to(self.dev), kl_m.to(self.dev)
        xin, y = x[:, :-1], x[:, 1:]
        with torch.no_grad():
            self.ancla()
            h0 = self.ocultos(xin)[kl_m]
            lp0 = F.linear(h0.to(self.W.dtype), self.W).float().log_softmax(-1) if h0.shape[0] else None
        self.experto()
        h = self.ocultos(xin)
        ce = kl = h.sum() * 0.0
        if ce_m.any():
            lp = F.linear(h[ce_m].to(self.W.dtype), self.W).float().log_softmax(-1)
            ce = -lp.gather(-1, y[ce_m][:, None])[:, 0].sum()
        if kl_m.any():
            lpk = F.linear(h[kl_m].to(self.W.dtype), self.W).float().log_softmax(-1)
            kl = (lp0.exp() * (lp0 - lpk)).sum()
        return ce, kl

    @property
    def torch_(self):
        return self.torch

    def nll(self, v):
        torch = self.torch
        out = []
        with torch.no_grad():
            for i in range(0, len(v), 4):
                w = torch.tensor(np.asarray(v[i:i + 4]).astype(np.int64), device=self.dev)
                self.experto()
                h = self.ocultos(w[:, :-1])
                out.append(float(self.CE.apply(h.reshape(-1, h.shape[-1]), self.W, w[:, 1:].reshape(-1), 1024)) / w[:, 1:].numel())
        return float(np.mean(out)) if out else float("nan")

    def pesos(self):
        return {C.clave_experto("bloq", l, pr): getattr(self.m.model.layers[l].mlp.expertos[0], pr).weight.detach().to(self.torch.bfloat16).contiguous().cpu()
                for l in range(self.lo, self.hi) for pr in C.PROYECCIONES}


def optimizador(torch, params, a):
    if a.opt8 and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95)), "adamw8bit"
        except ImportError:
            C.log("aviso: sin bitsandbytes; AdamW normal (el doble de memoria para el optimizador)")
    return torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95)), "adamw"


def cmd_entrenar(a):
    import torch
    from safetensors.torch import save_file
    P = plan(a)
    E = D(a) / "experto"
    if (E / "experto.json").exists():
        C.log("entrenar: ya está"); return
    t_ini = time.time()
    e = Entreno(torch, P, a)
    W = ventanas(a, "texto")
    Ap = ventanas(a, "apartado")
    qs = preguntas(a)
    gen = [(f["ids"], f["n_prompt"]) for f in C.leer_jsonl(D(a) / "gen" / "general.jsonl")] if (D(a) / "gen" / "general.jsonl").exists() else []
    prop = secuencias_chat(e.tok, [q for q in qs if q["tipo"] == "propia"], "bloq:instr")
    ajen = secuencias_chat(e.tok, [q for q in qs if q["tipo"] == "ajena"], "bloq:instr")
    if not prop:
        raise SystemExit("sin preguntas propias para entrenar")
    B_ = a.por_paso
    pv = len(W) // B_
    fin = a.vueltas * pv
    s_dec = int(round((1 - a.decae) * fin))
    warm = max(1, min(a.warmup, s_dec // 2))
    opt, tipo_opt = optimizador(torch, e.params, a)
    ruta_est = D(a) / "estado.pt"
    ini, curva, vals, n_tok, t_util = 0, [], [], 0, 0.0
    if ruta_est.exists():
        z = torch.load(ruta_est, map_location=e.dev, weights_only=False)
        with torch.no_grad():
            for p, q in zip(e.params, z["params"]):
                p.copy_(q.to(p.device))
        opt.load_state_dict(z["opt"])
        ini, curva, vals, n_tok, t_util = z["paso"], z["curva"], z["vals"], z["n_tok"], z["t_util"]
        del z
        C.log(f"entrenar: sigue del paso {ini}")
    orden = Orden(len(W), B_, pv)
    v_no = np.asarray(Ap[:min(16, len(Ap))]).astype(np.int64)
    v_si = np.asarray(W[sorted(C.rng("bloq:val").permutation(len(W))[:16].tolist())]).astype(np.int64)
    micro = min(a.micro, B_)
    if e.cuda:
        torch.cuda.reset_peak_memory_stats()
    t_guardado = time.time()
    C.log(f"entrenar {P['nombre']}: {fin} pasos ({a.vueltas} vueltas de {pv}), {len(prop)} propias, {len(ajen)} ajenas, {len(gen)} generales, "
          f"{sum(p.numel() for p in e.params) / 1e9:.2f} B parámetros, {tipo_opt}")
    for s in range(ini, fin):
        t0 = time.time()
        lr = tasa(a.lr, s, warm, s_dec, fin)
        for g_ in opt.param_groups:
            g_["lr"] = lr
        lote = np.stack([np.asarray(W[int(i)]) for i in orden.ventanas(s)]).astype(np.int64)
        chat = ([(prop[i], True) for i in orden.tomar("propias", len(prop), a.qa_por_paso, s)] +
                [(ajen[i], False) for i in orden.tomar("ajenas", len(ajen), a.ajenas_por_paso, s)] +
                [(gen[i], False) for i in orden.tomar("general", len(gen), a.general_por_paso, s)])
        n_ce = max(1, sum(len(q) - n_p for (q, n_p), pr in chat if pr))
        n_kl = max(1, sum((n_p - 1) if pr else (len(q) - 1) for (q, n_p), pr in chat))
        while True:                                       # si no cabe, micro-lotes la mitad de grandes
            try:
                opt.zero_grad(set_to_none=True)
                t_txt = t_ce = t_kl = 0.0
                for j in range(0, B_, micro):
                    w = torch.tensor(lote[j:j + micro], device=e.dev)
                    loss = e.perdida_texto(w) * (len(w) / B_)
                    loss.backward()
                    t_txt += float(loss.detach())
                    del loss
                mc = max(1, min(MICRO_CHAT, micro * 4))
                for j in range(0, len(chat), mc):
                    tr = chat[j:j + mc]
                    c_, k_ = e.perdida_chat([q for q, _ in tr], [pr for _, pr in tr])
                    loss = a.alfa * c_ / n_ce + a.beta * k_ / n_kl
                    loss.backward()
                    t_ce += float(c_.detach()) / n_ce
                    t_kl += float(k_.detach()) / n_kl
                    del loss, c_, k_
                break
            except torch.OutOfMemoryError:
                loss = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if micro <= 1:
                    raise
                micro //= 2
                C.log(f"paso {s}: no cabe en memoria; sigue con micro-lotes de {micro}")
        torch.nn.utils.clip_grad_norm_(e.params, 1.0)
        opt.step()
        if e.cuda:
            torch.cuda.synchronize()
        t_util += time.time() - t0
        n_tok += B_ * (lote.shape[1] - 1)
        if s % a.curva_cada == 0 or s == fin - 1:
            curva.append({"paso": s, "lr": lr, "texto": t_txt, "chat": t_ce, "kl": t_kl})
            C.log(f"paso {s}/{fin} (vuelta {s // pv + 1}) | lr {lr:.2e} | texto {t_txt:.4f} | chat {t_ce:.4f} | KL {t_kl:.4f} | "
                  f"{n_tok / max(1e-9, t_util):,.0f} tok/s")
        if (s + 1) % a.val_cada == 0 or s == fin - 1:
            vals.append({"paso": s + 1, "nll_leidas": e.nll(v_si), "nll_no_leidas": e.nll(v_no)})
            C.log(f"tras {s + 1} pasos: NLL leídas {vals[-1]['nll_leidas']:.4f}, no leídas {vals[-1]['nll_no_leidas']:.4f}")
        if a.guardar_cada_min and time.time() - t_guardado > 60 * a.guardar_cada_min and s < fin - 1:
            torch.save({"paso": s + 1, "params": [p.detach().cpu().clone() for p in e.params], "opt": opt.state_dict(), "curva": curva, "vals": vals,
                        "n_tok": n_tok, "t_util": t_util}, str(ruta_est) + ".tmp")
            os.replace(str(ruta_est) + ".tmp", ruta_est)
            t_guardado = time.time()
            C.log(f"estado guardado en el paso {s + 1}")
    E.mkdir(parents=True, exist_ok=True)
    save_file(e.pesos(), str(E / "pesos.safetensors.tmp"), metadata={"formato": C.FORMATO_EXPERTO})
    os.replace(E / "pesos.safetensors.tmp", E / "pesos.safetensors")
    info = C.leer(D(a) / "datos" / "info.json") or {}
    gpu = torch.cuda.get_device_name(0) if e.cuda else "cpu"
    ficha = {
        "formato": C.FORMATO_EXPERTO, "nombre": P["nombre"], "descripcion": P.get("descripcion", ""), "ancla": P["ancla"], "tramo": P["tramo"],
        "tipo": "ffn", "proyecciones": list(C.PROYECCIONES), "parametros": int(sum(p.numel() for p in e.params)), "dtype": "bfloat16",
        "pesos": {"archivo": "pesos.safetensors", "claves": "bloq", "bytes": (E / "pesos.safetensors").stat().st_size, "sha256": C.sha_archivo(E / "pesos.safetensors")},
        "receta": {"version": VERSION, "brazo": "F", "vueltas": a.vueltas, "tokens_unicos": int(len(W) * W.shape[1] - len(W)), "largo": int(W.shape[1] - 1),
                   "por_paso": B_, "lr": a.lr, "programa": "WSD", "calentamiento": warm, "decae": a.decae, "pasos": fin, "qa_por_paso": a.qa_por_paso,
                   "ajenas_por_paso": a.ajenas_por_paso, "general_por_paso": a.general_por_paso, "alfa_ce": a.alfa, "beta_kl": a.beta,
                   "optimizador": tipo_opt, "weight_decay": 0.01, "betas": [0.9, 0.95], "recorte": 1.0, "maestros": "bf16" if a.maestros_bf16 else "fp32",
                   "checkpoint_activaciones": bool(a.checkpoint), "micro_lote": micro},
        "datos": {"corpus": info.get("corpus"), "ajeno": info.get("ajeno"), "documentos": info.get("documentos"), "archivos": info.get("archivos"),
                  "descontaminacion": {"items": info.get("items_descontaminacion"), "ngrama": info.get("ngrama"), "documentos_quitados": info.get("contaminados")},
                  "preguntas_propias": len(prop), "preguntas_ajenas": len(ajen), "generales": len(gen),
                  "redactor": (C.leer(D(a) / "gen" / "preguntas.json") or {}).get("redactor")},
        "entrenamiento": {"gpu": gpu, "segundos": round(t_util, 1), "segundos_totales": round(time.time() - t_ini, 1), "tokens_texto": n_tok,
                          "tok_s": round(n_tok / max(1e-9, t_util)), "vram_pico_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 2) if e.cuda else None,
                          "fecha": time.strftime("%Y-%m-%d"), "curva": curva, "val": vals},
        "sonda": None,
    }
    C.escribir(E / "experto.json", ficha)
    if ruta_est.exists():
        ruta_est.unlink()
    C.log(f"experto {P['nombre']} guardado en {E}: {ficha['entrenamiento']['tok_s']:,} tok/s, {t_util / 60:.1f} min, {ficha['entrenamiento']['vram_pico_gb']} GB")


# =============================================================================================== main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("etapa", choices=("datos", "preguntas", "general", "entrenar", "todo"))
    ap.add_argument("--salida", required=True, help="carpeta de trabajo del experto")
    g = ap.add_argument_group("datos")
    g.add_argument("--nombre", help="nombre del experto (el que verá el enrutador)")
    g.add_argument("--descripcion", default="", help="de qué es el experto (va a experto.json)")
    g.add_argument("--ancla", default="Qwen/Qwen3-8B")
    g.add_argument("--tramo", default="8-28", help="capas [desde-hasta) cuyo FFN se entrena")
    g.add_argument("--corpus", nargs="+", help="archivos .jsonl/.jsonl.gz o carpetas con los documentos del dominio")
    g.add_argument("--ajeno", nargs="*", help="documentos de OTRO dominio (para la KL); recomendado")
    g.add_argument("--campo", default="texto", help="campo del texto en el jsonl")
    g.add_argument("--descontaminar", nargs="*", help="tareas jsonl cuyas preguntas no deben estar en el texto (n-gramas)")
    g.add_argument("--tokens", type=int, default=10_000_000, help="tokens únicos de texto")
    g.add_argument("--apartados", type=int, default=400_000, help="tokens apartados (no se entrenan; NLL de control)")
    g.add_argument("--tokens-ajenos", type=int, default=1_500_000)
    g.add_argument("--largo", type=int, default=1024)
    g.add_argument("--ngrama", type=int, default=13)
    g.add_argument("--min-caracteres", type=int, default=500)
    g = ap.add_argument_group("preguntas y general")
    g.add_argument("--redactor", default="Qwen/Qwen2.5-7B-Instruct")
    g.add_argument("--idioma-preguntas", default="in English", help="«in English» o «in Spanish»")
    g.add_argument("--pasajes", type=int, default=8000, help="pasajes del texto para preguntas propias")
    g.add_argument("--pasajes-ajenos", type=int, default=1500)
    g.add_argument("--n-general", type=int, default=1200)
    g.add_argument("--max-test", type=int, default=8)
    g.add_argument("--max-abierta", type=int, default=320)
    g.add_argument("--parte", default="", help="k/n: solo esa parte de los pasajes (para repartir entre GPU)")
    g = ap.add_argument_group("entrenar")
    g.add_argument("--vueltas", type=int, default=2)
    g.add_argument("--lr", type=float, default=5e-5)
    g.add_argument("--por-paso", type=int, default=32, help="ventanas de texto por paso")
    g.add_argument("--micro", type=int, default=8, help="ventanas por micro-lote (se parte solo si no cabe)")
    g.add_argument("--qa-por-paso", type=int, default=32)
    g.add_argument("--ajenas-por-paso", type=int, default=8)
    g.add_argument("--general-por-paso", type=int, default=16)
    g.add_argument("--alfa", type=float, default=1.0, help="peso de la CE de las preguntas propias")
    g.add_argument("--beta", type=float, default=1.0, help="peso de la KL al ancla")
    g.add_argument("--warmup", type=int, default=30)
    g.add_argument("--decae", type=float, default=0.1)
    g.add_argument("--checkpoint", action="store_true", help="recomputar activaciones (menos memoria, ~30 %% más lento)")
    g.add_argument("--maestros-bf16", action="store_true", help="pesos del experto en bf16 (ahorra 6 GB; con lr bajos se pierden actualizaciones)")
    g.add_argument("--sin-opt8", dest="opt8", action="store_false", help="AdamW normal en vez del de 8 bits")
    g.add_argument("--curva-cada", type=int, default=10)
    g.add_argument("--val-cada", type=int, default=100)
    g.add_argument("--guardar-cada-min", type=float, default=30, help="estado para reanudar cada tantos minutos (0: nunca)")
    a = ap.parse_args()
    if a.etapa in ("datos", "todo") and not (a.nombre and a.corpus):
        ap.error("datos necesita --nombre y --corpus")
    etapas = {"datos": cmd_datos, "preguntas": cmd_preguntas, "general": cmd_general, "entrenar": cmd_entrenar}
    for et in (("datos", "preguntas", "general", "entrenar") if a.etapa == "todo" else (a.etapa,)):
        etapas[et](a)


if __name__ == "__main__":
    main()
