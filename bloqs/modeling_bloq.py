"""BLOQ: un Qwen3 congelado (el ancla) con N expertos FFN en un tramo de capas y un enrutador por secuencia.

En cada capa L del tramo, el FFN es
    y = ancla(x) + peso * sum_i p_i * (experto_i(x) - ancla(x))
con los mismos p_i en todas las capas y en todos los tokens de la secuencia. Las capas fuera del tramo, la atención, las
normalizaciones, los embeddings y la cabeza son los del ancla, sin tocar.

El enrutador (modo «evidencia») se ejecuta dentro de forward(), en la primera pasada de cada secuencia (el prefill de generate o
una pasada sin caché): mide el log p medio del mensaje del usuario con cada experto solo (N pasadas del prompt), hace
softmax(ev / tau), se queda con los k mejores (renormalizados) y fija esos pesos para toda la generación.

Uso:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ruta, trust_remote_code=True)
    m = AutoModelForCausalLM.from_pretrained(ruta, trust_remote_code=True, dtype="bfloat16", device_map="auto")
    ids = tok.apply_chat_template([{"role": "user", "content": "..."}], add_generation_prompt=True, enable_thinking=False,
                                  return_tensors="pt", return_dict=True).to(m.device)
    out = m.generate(**ids, max_new_tokens=256)
    m.bloq_ultimo          # evidencia y pesos que eligió el enrutador para cada fila del lote

Otros modos: m.bloq_ancla() (solo el ancla), m.bloq_fijar({"cardio": 0.75}) (pesos a mano), m.bloq_enrutar() (el enrutador).
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import Qwen3ForCausalLM
from transformers.activations import ACT2FN
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

try:
    from .configuration_bloq import BloqConfig
except ImportError:  # (cargado como archivo suelto)
    from configuration_bloq import BloqConfig


class _Estado:
    """Lo que leen todas las capas del tramo en la pasada en curso: un experto solo (evidencia) o un peso por fila y experto."""

    def __init__(self):
        self.solo = None      # índice de un experto que sustituye al FFN del ancla (peso 1, sin ancla)
        self.w = None         # [B, N] pesos por fila (ya multiplicados por «peso»); None: el ancla
        self.cols = []        # expertos con algún peso distinto de 0 en el lote

    def poner(self, w):
        self.solo = None
        if w is None:
            self.w, self.cols = None, []
        else:
            self.w = w.float()
            self.cols = [int(j) for j in torch.nonzero((self.w != 0).any(0)).flatten().tolist()]
            if not self.cols:
                self.w = None

    def copia(self):
        return self.solo, self.w, list(self.cols)

    def volver(self, c):
        self.solo, self.w, self.cols = c[0], c[1], list(c[2])


class BloqMLP(nn.Module):
    """El FFN de una capa del tramo: el del ancla (gate_proj, up_proj, down_proj: los mismos nombres que Qwen3MLP, así que sus pesos
    son los del ancla sin renombrar) y una lista de expertos con la misma forma."""

    def __init__(self, config, n_expertos):
        super().__init__()
        self.hidden_size, self.intermediate_size = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.expertos = nn.ModuleList([Qwen3MLP(config) for _ in range(n_expertos)])
        object.__setattr__(self, "_estado", None)

    def ancla(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def forward(self, x):
        e = self._estado
        if e is None or (e.solo is None and e.w is None):
            return self.ancla(x)
        if e.solo is not None:
            return self.expertos[e.solo](x)
        w = e.w.to(x.device)
        if w.shape[0] != x.shape[0]:                     # (generate con num_return_sequences o haces: filas repetidas)
            if x.shape[0] % w.shape[0]:
                raise RuntimeError(f"BLOQ: {w.shape[0]} filas de pesos para un lote de {x.shape[0]}")
            w = w.repeat_interleave(x.shape[0] // w.shape[0], 0)
        forma = (-1,) + (1,) * (x.dim() - 1)
        y0 = self.ancla(x)
        y0f = y0.float()
        y = y0f
        for j in e.cols:                                  # la suma en fp32: un solo redondeo al final
            y = y + w[:, j].reshape(forma) * (self.expertos[j](x).float() - y0f)
        return y.to(y0.dtype)


def _largo_cache(kw):
    c = kw.get("cache", kw.get("past_key_values"))
    if c is None:
        return 0
    try:
        return int(c.get_seq_length())
    except Exception:                                     # (formatos antiguos de caché: tuplas)
        try:
            return int(c[0][0].shape[-2])
        except Exception:
            return 0


def _buscar(seq, sub, desde=0):
    n = len(sub)
    for i in range(desde, len(seq) - n + 1):
        if seq[i:i + n] == sub:
            return i
    return -1


def _buscar_ultimo(seq, sub):
    n = len(sub)
    for i in range(len(seq) - n, -1, -1):
        if seq[i:i + n] == sub:
            return i
    return -1


class BloqForCausalLM(Qwen3ForCausalLM):
    config_class = BloqConfig
    _no_split_modules = ["Qwen3DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        if not config.bloq_tramo:
            raise ValueError("BLOQ: falta bloq_tramo en la configuración")
        lo, hi = config.bloq_tramo
        if not 0 <= lo < hi <= config.num_hidden_layers:
            raise ValueError(f"BLOQ: el tramo {lo}-{hi} no cabe en {config.num_hidden_layers} capas")
        self._bloq = _Estado()
        n = len(config.bloq_expertos)
        for l in range(lo, hi):
            m = BloqMLP(config, n)
            object.__setattr__(m, "_estado", self._bloq)
            self.model.layers[l].mlp = m
        self._bloq_modo, self._bloq_fijos = "router", None
        self.bloq_ultimo = None

    # ------------------------------------------------------------------------------------------ modos
    @property
    def bloq_nombres(self):
        return list(self.config.bloq_expertos)

    def bloq_ancla(self):
        """Solo el ancla (como el Qwen3 de partida)."""
        self._bloq_modo, self._bloq_fijos = "ancla", None
        self._bloq.poner(None)

    def bloq_enrutar(self):
        """El enrutador decide en cada prefill (el modo por defecto)."""
        self._bloq_modo, self._bloq_fijos = "router", None

    def bloq_fijar(self, pesos):
        """Pesos a mano: {nombre: w}, un vector [N] (para todas las filas) o una matriz [B, N] (una fila por secuencia del lote).
        Son los pesos finales: no se multiplican por router.peso."""
        if isinstance(pesos, dict):
            desconocidos = set(pesos) - set(self.bloq_nombres)
            if desconocidos:
                raise KeyError(f"BLOQ: expertos desconocidos {sorted(desconocidos)}")
            v = torch.zeros(len(self.bloq_nombres))
            for k, w in pesos.items():
                v[self.bloq_nombres.index(k)] = float(w)
            pesos = v
        w = torch.as_tensor(pesos, dtype=torch.float32)
        if w.dim() == 1:
            w = w[None]
        if w.shape[-1] != len(self.bloq_nombres):
            raise ValueError(f"BLOQ: {w.shape[-1]} pesos para {len(self.bloq_nombres)} expertos")
        self._bloq_modo, self._bloq_fijos = "fijo", w

    # ------------------------------------------------------------------------------------------ enrutador
    def _tramo_contenido(self, ids, am):
        """[a, b) del mensaje del usuario (el último) en una fila sin relleno; si no se encuentra la plantilla, todo menos el primero."""
        pl = self.config.bloq_router.get("plantilla") or {}
        ini, fin = list(pl.get("inicio") or []), list(pl.get("fin") or [])
        reales = [i for i, m in enumerate(am) if m]
        if not reales:
            return 0, 0
        s0 = reales[0]
        seq = ids[s0:]
        if ini:
            j = _buscar_ultimo(seq, ini)
            if j >= 0:
                a = j + len(ini)
                b = _buscar(seq, fin, a) if fin else -1
                b = b if b > a else len(seq)
                if b - a >= 1:
                    return s0 + max(1, a), s0 + b
        return s0 + 1, s0 + len(seq)

    @torch.no_grad()
    def bloq_evidencia(self, input_ids, attention_mask=None):
        """[B, N] (fp64): log p medio de los tokens del mensaje del usuario con cada experto solo."""
        B, T = input_ids.shape
        am = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        ids_l, am_l = input_ids.tolist(), am.tolist()
        tramos = [self._tramo_contenido(ids_l[r], am_l[r]) for r in range(B)]
        N = len(self.bloq_nombres)
        ev = torch.zeros(B, N, dtype=torch.float64)
        if T < 2 or N == 0:
            return ev
        M = torch.zeros(B, T - 1, dtype=torch.bool)
        for r, (a, b) in enumerate(tramos):
            if b > a:
                M[r, a - 1:b - 1] = True                 # la posición t predice el token t + 1
        dev = input_ids.device
        pos = (am.long().cumsum(-1) - 1).clamp(min=0)
        W = self.lm_head.weight
        lote = max(1, int(self.config.bloq_router.get("lote_evidencia") or 8))
        previo = self._bloq.copia()
        try:
            for i in range(N):
                self._bloq.solo = i
                for r0 in range(0, B, lote):
                    sl = slice(r0, r0 + lote)
                    h = self.model(input_ids=input_ids[sl], attention_mask=am[sl], position_ids=pos[sl], use_cache=False).last_hidden_state
                    m = M[sl].to(h.device)
                    hs = h[:, :-1][m]
                    ys = input_ids[sl][:, 1:].to(h.device)[m]
                    lp = torch.empty(hs.shape[0], device=h.device, dtype=torch.float32)
                    for c in range(0, hs.shape[0], 1024):
                        z = nn.functional.linear(hs[c:c + 1024].to(W.device, W.dtype), W).float()
                        lp[c:c + 1024] = (z.gather(-1, ys[c:c + 1024, None].to(z.device))[:, 0] - torch.logsumexp(z, -1)).to(lp.device)
                    cuenta = m.sum(1)
                    fila = torch.repeat_interleave(torch.arange(m.shape[0], device=h.device), cuenta)
                    suma = torch.zeros(m.shape[0], device=h.device, dtype=torch.float64).index_add_(0, fila, lp.double())
                    ev[sl, i] = (suma / cuenta.clamp(min=1)).cpu()
        finally:
            self._bloq.volver(previo)
        del dev
        return ev

    @staticmethod
    def bloq_reparto(ev, tau, k, peso):
        """peso * top-k renormalizado de softmax(ev / tau), por fila. ev [B, N] -> [B, N] (fp32)."""
        ev = torch.as_tensor(ev, dtype=torch.float64)
        p = torch.softmax(ev / float(tau), -1)
        k = int(k)
        if 0 < k < p.shape[1]:
            idx = torch.topk(p, k, dim=-1, sorted=False).indices
            q = torch.zeros_like(p).scatter_(1, idx, p.gather(1, idx))
            p = q / q.sum(1, keepdim=True)
        return (float(peso) * p).float()

    def bloq_pesos(self, input_ids, attention_mask=None):
        r = self.config.bloq_router
        ev = self.bloq_evidencia(input_ids, attention_mask)
        w = self.bloq_reparto(ev, r["tau"], r["k"], r["peso"])
        self.bloq_ultimo = {"evidencia": ev, "pesos": w, "nombres": self.bloq_nombres}
        return w

    # ------------------------------------------------------------------------------------------ pasada
    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        if self._bloq_modo == "ancla":
            self._bloq.poner(None)
        elif self._bloq_modo == "fijo":
            self._bloq.poner(self._bloq_fijos)
        elif _largo_cache(kwargs) == 0:                   # primera pasada de la secuencia: decide el enrutador
            if input_ids is None:
                raise ValueError("BLOQ: el enrutador necesita input_ids (no inputs_embeds); o fija los pesos con bloq_fijar()")
            self._bloq.poner(self.bloq_pesos(input_ids, attention_mask))
        elif self._bloq.w is None and self._bloq.solo is None and self.bloq_ultimo is None:
            raise RuntimeError("BLOQ: pasada con caché sin prefill previo: el enrutador no ha decidido")
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, **kwargs)


__all__ = ["BloqConfig", "BloqForCausalLM", "BloqMLP"]
