"""Configuración de un modelo BLOQ: un Qwen3 (el ancla) con expertos FFN en un tramo de capas y un enrutador.

Se guarda en config.json junto a la del ancla. Campos propios:
  bloq_tramo      [desde, hasta): capas cuyo FFN lleva expertos (las demás son las del ancla, intactas)
  bloq_expertos   nombres de los expertos, en el orden de sus pesos (model.layers.L.mlp.expertos.I)
  bloq_router     cómo se reparte el peso entre expertos (ver ROUTER_DEF)
"""
from transformers import Qwen3Config

ROUTER_DEF = {
    "modo": "evidencia",   # log p medio del contenido del prompt con cada experto solo -> softmax(ev / tau) -> top-k
    "tau": 0.09487,        # temperatura del softmax
    "k": 2,                # expertos activos por secuencia (renormalizados)
    "peso": 0.75,          # salida = ancla + peso * sum_i p_i (experto_i - ancla), en cada capa del tramo
    "plantilla": None,     # {"inicio": [ids], "fin": [ids]}: dónde empieza y acaba el mensaje del usuario en la plantilla de chat
    "lote_evidencia": 8,   # secuencias por pasada al medir la evidencia
}


class BloqConfig(Qwen3Config):
    model_type = "bloq"

    def __init__(self, bloq_tramo=None, bloq_expertos=None, bloq_router=None, bloq_version="0", **kwargs):
        self.bloq_tramo = [int(x) for x in bloq_tramo] if bloq_tramo else None
        self.bloq_expertos = list(bloq_expertos or [])
        self.bloq_router = {**ROUTER_DEF, **(bloq_router or {})}
        self.bloq_version = str(bloq_version)
        super().__init__(**kwargs)
