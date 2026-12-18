"""Lo que comparten los guiones: archivos, plantilla de chat, preguntas tipo test, puntuación por letra y carga de un BLOQ a partir
del ancla y una lista de expertos (sin empaquetar)."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np

FORMATO_EXPERTO = "bloq-experto-1"
FORMATO_CALIBRACION = "bloq-calibracion-1"
PROYECCIONES = ("gate_proj", "up_proj", "down_proj")
LETRAS = "ABCDE"
FORMATO_TEST = {
    "en": {"instruccion": "Answer the multiple-choice question with the letter of the correct option.", "opciones": "Options",
           "contexto": "Context", "pregunta": "Question"},
    "es": {"instruccion": "Responde a la pregunta tipo test con la letra de la opción correcta.", "opciones": "Opciones",
           "contexto": "Contexto", "pregunta": "Pregunta"},
}
PREFIJO_RESPUESTA = {"en": "The correct answer is", "es": "La respuesta correcta es"}
MAX_PROMPT = int(os.environ.get("BLOQ_MAX_PROMPT") or 3072)    # tokens; como en la fase 1 (las preguntas con fragmentos caben enteras)


# =============================================================================================== archivos
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def leer(p, defecto=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return defecto


def escribir(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def leer_jsonl(f):
    f = Path(f)
    abrir = gzip.open if f.suffix == ".gz" else open
    with abrir(f, "rt", encoding="utf-8") as g:
        return [json.loads(l) for l in g if l.strip()]


def escribir_jsonl(f, filas):
    f = Path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as g:
        for r in filas:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, f)


def sha(t):
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def sha_archivo(ruta, bloque=1 << 24):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        while True:
            b = f.read(bloque)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def rng(clave):
    return np.random.default_rng(int(sha(clave)[:8], 16))


def parte(lista, p):
    """La parte k de n (k desde 1) de una lista: las posiciones k-1, k-1+n, …"""
    if not p:
        return list(lista)
    k, n = (int(x) for x in p.split("/"))
    return [x for i, x in enumerate(lista) if i % n == k - 1]


# =============================================================================================== plantilla de chat
def ids(tok, t):
    return tok(t, add_special_tokens=False)["input_ids"]


def con_plantilla(tok, contenido):
    """(ids del prompt con la plantilla de chat, sin pensamiento; [a, b) del contenido dentro de él)."""
    if getattr(tok, "chat_template", None):
        try:
            texto = tok.apply_chat_template([{"role": "user", "content": contenido}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            texto = tok.apply_chat_template([{"role": "user", "content": contenido}], tokenize=False, add_generation_prompt=True)
    else:
        texto = f"User: {contenido}\nAssistant:"
    x, c = ids(tok, texto), ids(tok, contenido)
    ini = texto.find(contenido)
    try:
        of = tok(texto, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        dentro = [i for i, (u, v) in enumerate(of) if v > u and v > ini and u < ini + len(contenido)]
        if ini >= 0 and len(of) == len(x) and len(dentro) >= 2:
            return x, [dentro[0], dentro[-1] + 1]
    except Exception:
        pass
    a = next((i for i in range(len(x) - len(c) + 1) if x[i:i + len(c)] == c), None)
    return x, ([a, a + len(c)] if a is not None and len(c) >= 2 else [0, len(x)])


def plantilla_router(tok):
    """{"inicio": ids justo antes del mensaje del usuario, "fin": ids justo después}: lo que busca el enrutador dentro del modelo."""
    marca = "BLOQ zz marca qq contenido"
    x, (a, b) = con_plantilla(tok, marca)
    if (a, b) == (0, len(x)):
        return None
    im = tok.convert_tokens_to_ids("<|im_start|>") if getattr(tok, "chat_template", None) else None
    j = max((i for i in range(a) if x[i] == im), default=max(0, a - 3)) if im is not None else max(0, a - 3)
    return {"inicio": x[j:a], "fin": x[b:b + 1]}


def ids_fin(tok):
    fin = {tok.eos_token_id} if tok.eos_token_id is not None else set()
    x = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(x, int) and x >= 0 and x != tok.unk_token_id:
        fin.add(x)
    return sorted(fin)


# =============================================================================================== preguntas tipo test
def entrada(idioma, enunciado, opciones, contexto=None):
    f = FORMATO_TEST[idioma]
    ops = "\n".join(f"{LETRAS[i]}. {' '.join(str(o).split())}" for i, o in enumerate(opciones))
    pre = f"{f['contexto']}: {' '.join(str(contexto).split())}\n\n{f['pregunta']}: " if contexto else ""
    return f"{pre}{' '.join(str(enunciado).split())}\n\n{f['opciones']}:\n{ops}"


def item_de(r):
    """Normaliza una fila de tarea: {id, entrada | (pregunta, opciones[, contexto]), respuesta, idioma[, duenos, grupo]}."""
    idioma = r.get("idioma", "en")
    if "entrada" not in r:
        r = {**r, "entrada": entrada(idioma, r["pregunta"], r["opciones"], r.get("contexto")), "n_opciones": len(r["opciones"])}
    n = int(r.get("n_opciones") or len(re.findall(r"^[A-E]\. ", r["entrada"], re.M)) or 4)
    return {**r, "idioma": idioma, "n_opciones": n, "respuesta": int(r["respuesta"])}


def leer_tarea(f):
    return [item_de(r) for r in leer_jsonl(f)]


def prompt_test(tok, it):
    """(ids, [a, b) del contenido): la pregunta en chat; si no cabe en MAX_PROMPT, recortada por el principio."""
    ins = FORMATO_TEST.get(it["idioma"], FORMATO_TEST["en"])["instruccion"]
    x, tramo = con_plantilla(tok, f"{ins}\n\n{it['entrada']}")
    if len(x) <= MAX_PROMPT:
        return x, tramo
    e = ids(tok, it["entrada"])
    return con_plantilla(tok, f"{ins}\n\n{tok.decode(e[len(x) - MAX_PROMPT + 8:])}")


def letras(tok):
    """El token de cada letra tras «The correct answer is» (como sale al trocear la frase entera)."""
    pre, out = ids(tok, PREFIJO_RESPUESTA["en"]), []
    for l in LETRAS:
        full = ids(tok, f"{PREFIJO_RESPUESTA['en']} {l}")
        out.append(full[-1] if full[:len(pre)] == pre and len(full) == len(pre) + 1 else ids(tok, " " + l)[-1])
    if len(set(out)) != len(out):
        raise ValueError("las letras no tienen un token cada una en este tokenizador")
    return out


def prompts_letra(tok, items):
    chat = bool(getattr(tok, "chat_template", None))
    pre = {i: ids(tok, ("" if chat else " ") + PREFIJO_RESPUESTA[i]) for i in PREFIJO_RESPUESTA}
    return [prompt_test(tok, it)[0] + pre.get(it["idioma"], pre["en"]) for it in items]


def lotes_izq(torch, seqs, tokens_lote, pad):
    """Lotes por longitud con relleno a la izquierda: (índices, ids, máscara, posiciones)."""
    orden = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    i = 0
    while i < len(orden):
        j = i + 1
        while j < len(orden) and (j + 1 - i) * len(seqs[orden[j]]) <= tokens_lote:
            j += 1
        idx = orden[i:j]
        L = max(len(seqs[t]) for t in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        am = torch.zeros((len(idx), L), dtype=torch.long)
        for r, t in enumerate(idx):
            x[r, L - len(seqs[t]):] = torch.tensor(seqs[t])
            am[r, L - len(seqs[t]):] = 1
        yield idx, x, am, (am.cumsum(1) - 1).clamp(min=0)
        i = j


def puntuar(torch, m, tok, items, tokens_lote=16384, pesos=None, registro=None):
    """[n, 5]: log p de cada letra tras el prompt (opciones que no tiene: -inf). Con un BLOQ y pesos [n, N], cada fila con los
    suyos (se agrupan las filas con los mismos expertos activos, así cada lote solo calcula esos). Con registro (una lista) y un
    BLOQ con su enrutador, deja en registro[0] los pesos [n, N] que eligió para cada pregunta."""
    ls = letras(tok)
    Q = prompts_letra(tok, items)
    z = np.zeros((len(Q), len(ls)), np.float32)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    dev = next(m.parameters()).device
    grupos = {(): list(range(len(Q)))}
    if pesos is not None:
        grupos = {}
        for r, w in enumerate(np.asarray(pesos)):
            grupos.setdefault(tuple(np.flatnonzero(w != 0).tolist()), []).append(r)
    for cols, filas in grupos.items():
        sub = [Q[i] for i in filas]
        for idx, x, am, pos in lotes_izq(torch, sub, tokens_lote, pad):
            if pesos is not None:
                m.bloq_fijar(np.asarray(pesos, np.float32)[[filas[t] for t in idx]])
            with torch.no_grad():
                lg = m(input_ids=x.to(dev), attention_mask=am.to(dev), position_ids=pos.to(dev), use_cache=False, logits_to_keep=1).logits[:, -1]
            z[[filas[t] for t in idx]] = lg.float().log_softmax(-1)[:, ls].cpu().numpy()
            if registro is not None and pesos is None and getattr(m, "bloq_ultimo", None) is not None:
                if not registro:
                    registro.append(np.zeros((len(Q), len(m.bloq_nombres)), np.float32))
                registro[0][[filas[t] for t in idx]] = m.bloq_ultimo["pesos"].numpy()
    for i, it in enumerate(items):
        z[i, it["n_opciones"]:] = -np.inf
    return z


def generar(torch, m, tok, prompts, nuevos, lote=16):
    """Voraz, con caché: -> (textos, termina) de cada prompt (ids)."""
    fin = ids_fin(tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    dev = next(m.parameters()).device
    textos, termina = [None] * len(prompts), [False] * len(prompts)
    orden = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    for j in range(0, len(orden), lote):
        idx = orden[j:j + lote]
        L = max(len(prompts[t]) for t in idx)
        x = torch.full((len(idx), L), pad, dtype=torch.long)
        am = torch.zeros((len(idx), L), dtype=torch.long)
        for r, t in enumerate(idx):
            x[r, L - len(prompts[t]):] = torch.tensor(prompts[t])
            am[r, L - len(prompts[t]):] = 1
        with torch.no_grad():
            y = m.generate(input_ids=x.to(dev), attention_mask=am.to(dev), max_new_tokens=nuevos, do_sample=False, eos_token_id=fin, pad_token_id=pad)
        for r, t in enumerate(idx):
            nuevo = y[r, L:].tolist()
            corte = next((k for k, v in enumerate(nuevo) if v in fin), None)
            termina[t] = corte is not None
            textos[t] = tok.decode(nuevo[:corte] if corte is not None else nuevo, skip_special_tokens=True).strip()
    return textos, termina


# =============================================================================================== expertos
def leer_experto(d):
    """(ficha experto.json, ruta de los pesos) de la carpeta de un experto, con comprobaciones."""
    d = Path(d)
    f = leer(d / "experto.json")
    if not f or f.get("formato") != FORMATO_EXPERTO:
        raise ValueError(f"{d}: falta experto.json de formato {FORMATO_EXPERTO}")
    p = d / f["pesos"]["archivo"]
    if not p.exists():
        raise ValueError(f"{d}: falta {p.name}")
    if p.stat().st_size != f["pesos"]["bytes"]:
        raise ValueError(f"{d}: {p.name} no tiene los bytes de experto.json")
    return f, p


def clave_experto(formato, capa, proy):
    """El nombre del tensor de una proyección de una capa en pesos.safetensors: «bloq» (layers.L.mlp.P.weight) u «oreo» (L.ffn.P.weight)."""
    return f"layers.{capa}.mlp.{proy}.weight" if formato == "bloq" else f"{capa}.ffn.{proy}.weight"


def comprobar_compatibles(fichas):
    a = {(f["ancla"], tuple(f["tramo"])) for f in fichas}
    if len(a) != 1:
        raise ValueError(f"expertos de anclas o tramos distintos: {sorted(a)}")
    nombres = [f["nombre"] for f in fichas]
    if len(set(nombres)) != len(nombres):
        raise ValueError(f"nombres de experto repetidos: {nombres}")
    return fichas[0]["ancla"], list(fichas[0]["tramo"])


def desde_ancla(cls, ancla, cfg, **kw):
    """cls.from_pretrained del ancla con la config de BLOQ: los pesos de los expertos faltan en el ancla (se ponen después), así que
    se calla el aviso de transformers sobre ellos."""
    from transformers.utils import logging as hf_log
    antes = hf_log.get_verbosity()
    hf_log.set_verbosity_error()
    try:
        return cls.from_pretrained(ancla, config=cfg, **kw)
    finally:
        hf_log.set_verbosity(antes)


def config_bloq(ancla, tramo, nombres, router=None):
    """La BloqConfig del ancla (su config.json) con el tramo, los expertos y el enrutador."""
    from transformers import AutoConfig
    from .configuration_bloq import BloqConfig
    base = AutoConfig.from_pretrained(ancla).to_dict()
    for k in ("model_type", "architectures", "auto_map", "transformers_version", "_name_or_path", "dtype", "torch_dtype"):
        base.pop(k, None)
    return BloqConfig(bloq_tramo=tramo, bloq_expertos=nombres, bloq_router=router or {}, **base)


def cargar_bloq(torch, ancla, expertos, router=None, dtype=None, device_map=None, comprobar_sha=False):
    """Un BloqForCausalLM en memoria: los pesos del ancla (de Hugging Face o una carpeta) y los de cada experto (carpetas con
    experto.json). -> (modelo, tokenizador, fichas)."""
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from .modeling_bloq import BloqForCausalLM
    fichas, rutas = zip(*[leer_experto(d) for d in expertos]) if expertos else ((), ())
    if fichas:
        ancla_f, tramo = comprobar_compatibles(list(fichas))
        if ancla and ancla != ancla_f:
            log(f"aviso: los expertos son de {ancla_f}; se usa {ancla}")
    else:
        raise ValueError("hace falta al menos un experto")
    ancla = ancla or ancla_f
    if comprobar_sha:
        for f, p in zip(fichas, rutas):
            if sha_archivo(p) != f["pesos"]["sha256"]:
                raise ValueError(f"{p}: el sha256 no es el de experto.json")
    cfg = config_bloq(ancla, tramo, [f["nombre"] for f in fichas], router)
    cuda = torch.cuda.is_available()
    dtype = dtype or (torch.bfloat16 if cuda else torch.float32)
    t0 = time.time()
    m = desde_ancla(BloqForCausalLM, ancla, cfg, dtype=dtype, device_map=device_map or ("auto" if cuda else None))
    lo, hi = tramo
    with torch.no_grad():
        for i, (f, p) in enumerate(zip(fichas, rutas)):
            fmt = f["pesos"].get("claves", "bloq")
            with safe_open(str(p), framework="pt") as g:
                for l in range(lo, hi):
                    ex = m.model.layers[l].mlp.expertos[i]
                    for pr in PROYECCIONES:
                        w = getattr(ex, pr).weight
                        w.copy_(g.get_tensor(clave_experto(fmt, l, pr)).to(w.device, w.dtype))
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(ancla)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pl = plantilla_router(tok)
    if pl and not m.config.bloq_router.get("plantilla"):
        m.config.bloq_router["plantilla"] = pl
    log(f"BLOQ cargado: {ancla} + {len(fichas)} expertos en el tramo {lo}-{hi} ({time.time() - t0:.0f} s)")
    return m, tok, list(fichas)
