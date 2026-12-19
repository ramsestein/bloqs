#!/usr/bin/env python3
"""Genera las figuras SVG del README (docs/img/*.svg) con la paleta del documento del proyecto BLOQs.

    python docs/img/generar_figuras.py

Solo biblioteca estándar. Cada figura lleva fondo blanco propio, para que se lea igual en el modo claro y en el oscuro de GitHub.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

AQUI = Path(__file__).resolve().parent
FUENTE = "Inter, 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'SFMono-Regular', Menlo, Consolas, monospace"

# paleta (la del documento de presentación del proyecto)
AZUL, NEGRO, GRIS, GRIS_C, LINEA = "#34506e", "#141b33", "#5f6b7a", "#8593a8", "#d5dbe3"
VERDE_T, VERDE_S = "#3b7d23", "#5b9e3c"
BLOQUE = {   # tipo: (relleno, borde, texto)
    "base": ("#c9cef3", "#3e4b8c", "#27325f"),
    "area": ("#d3ebc4", "#5b9e3c", "#2f6b1d"),
    "tarea": ("#e1e3f9", "#7479d6", "#3d4199"),
    "router": ("#f9d9e7", "#c2185b", "#9c1450"),
    "blanco": ("#ffffff", "#aab4c2", NEGRO),
    "oscuro": (NEGRO, NEGRO, "#ffffff"),
}


def t(x, y, s, tam=14, peso=400, color=NEGRO, ancla="start", fuente=FUENTE, extra=""):
    return (f'<text x="{x}" y="{y}" font-family="{fuente}" font-size="{tam}" font-weight="{peso}" fill="{color}" '
            f'text-anchor="{ancla}" {extra}>{escape(s)}</text>')


def caja(x, y, w, h, tipo="blanco", r=10, trazo=1.6, discontinua=False, relleno=None):
    f, b, _ = BLOQUE[tipo]
    d = ' stroke-dasharray="6 5"' if discontinua else ""
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{relleno or f}" stroke="{b}" stroke-width="{trazo}"{d}/>'


def ladrillo(x, y, w, h, tipo, titulo="", sub="", tetones=3, discontinua=False, tam=15, opac=1.0):
    """Un bloque: cuerpo redondeado con tetones arriba."""
    f, b, c = BLOQUE[tipo]
    d = ' stroke-dasharray="6 5"' if discontinua else ""
    s = [f'<g opacity="{opac}">']
    tw, th = 22, 8
    for i in range(tetones):
        cx = x + w * (i + 1) / (tetones + 1) - tw / 2
        s.append(f'<rect x="{cx:.1f}" y="{y - th}" width="{tw}" height="{th + 4}" rx="3" fill="{f}" stroke="{b}" stroke-width="1.4"{d}/>')
    s.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{f}" stroke="{b}" stroke-width="1.6"{d}/>')
    if titulo and sub:
        s.append(t(x + w / 2, y + h / 2 - 3, titulo, tam, 700, c, "middle"))
        s.append(t(x + w / 2, y + h / 2 + 15, sub, 12, 400, c, "middle"))
    elif titulo:
        s.append(t(x + w / 2, y + h / 2 + 5, titulo, tam, 700, c, "middle"))
    s.append("</g>")
    return "".join(s)


def flecha(puntos, color=GRIS, discontinua=False, ancho=1.6, punta=True):
    d = "M " + " L ".join(f"{x} {y}" for x, y in puntos)
    dash = ' stroke-dasharray="6 5"' if discontinua else ""
    m = ' marker-end="url(#punta)"' if punta else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{ancho}"{dash}{m}/>'


def curva(x1, y1, x2, y2, color=GRIS):
    cx = (x1 + x2) / 2
    return f'<path d="M {x1} {y1} C {cx} {y1}, {cx} {y2}, {x2} {y2}" fill="none" stroke="{color}" stroke-width="1.6" marker-end="url(#punta)"/>'


def leyenda(x, y, items):
    s, cx = [], x
    for tipo, txt in items:
        s.append(caja(cx, y - 12, 16, 16, tipo, r=4, trazo=1.4))
        s.append(t(cx + 24, y + 1, txt, 13, 400, GRIS))
        cx += 46 + len(txt) * 7.2
    return "".join(s)


def svg(nombre, w, h, cuerpo, titulo):
    out = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(titulo)}">'
           f'<title>{escape(titulo)}</title>'
           f'<defs><marker id="punta" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
           f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{GRIS}"/></marker></defs>'
           f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="16" fill="#ffffff" stroke="{LINEA}"/>'
           + "".join(cuerpo) + "</svg>\n")
    (AQUI / nombre).write_text(out, encoding="utf-8")
    print(f"{nombre}: {w}×{h}")


def cabecera():
    c = [t(60, 92, "AI-LAB · HOSPITAL CLÍNIC DE BARCELONA", 15, 700, VERDE_T, extra='letter-spacing="3"'),
         t(60, 152, "Proyecto", 36, 800, VERDE_T),
         t(54, 262, "BLOQs", 128, 900, AZUL, extra='letter-spacing="-3"'),
         t(60, 318, "modelos de IA a medida, montados con piezas compartidas.", 27, 700, NEGRO),
         t(60, 362, "BASES · BLOQUES DE ÁREA · BLOQUES DE TAREA · ENRUTADORES", 14, 700, GRIS, extra='letter-spacing="2.5"'),
         f'<line x1="60" y1="392" x2="790" y2="392" stroke="{LINEA}"/>',
         t(60, 420, "BLOQ_v0: Qwen3-8B + 11 bloques de área + enrutador · se carga con transformers", 15, 400, GRIS)]
    x, w, h, y = 900, 240, 42, 400
    for tipo, txt in (("base", "Ancla · Qwen3-8B"), ("area", "Cardiorrespiratorio"), ("area", "Farmacología"),
                      ("area", "… hasta 11 áreas"), ("router", "Enrutador")):
        y -= h + 12
        c.append(ladrillo(x, y, w, h, tipo, txt, tam=14, opac=0.85 if txt.startswith("…") else 1))
    c.append(t(x + w / 2, 428, "cada pieza es un bloque; el modelo, lo que se monta", 12, 400, GRIS, "middle"))
    svg("cabecera.svg", 1200, 450, c, "Proyecto BLOQs: modelos de IA a medida, montados con piezas compartidas")


def piezas():
    c = []
    datos = (("base", "Ancla", "Qwen3-8B, congelada", "Nadie: es común", "No se entrena", None, False),
             ("area", "Bloque de área", "copia del FFN, capas 8–27", "Cada hospital o persona", "Sus textos, en su equipo",
              ("sus textos no salen del hospital", "router"), False),
             ("router", "Enrutador", "elige los bloques", "Se calibra por tarea", "Preguntas de validación", None, False),
             ("tarea", "Bloque de tarea", "enseña un trabajo", "Cualquiera", "Ejemplos de entrada y salida", ("todavía no en BLOQ_v0", "blanco"), True))
    for i, (tipo, ti, sub, quien, con, pastilla, disc) in enumerate(datos):
        x = 40 + i * 285
        c.append(ladrillo(x, 70, 260, 92, tipo, ti, sub, discontinua=disc, tam=18))
        c.append(t(x + 130, 196, quien, 14, 700, NEGRO, "middle"))
        c.append(t(x + 130, 216, con, 13, 400, GRIS, "middle"))
        if pastilla:
            txt, ptipo = pastilla
            pw = len(txt) * 7 + 26
            c.append(caja(x + 130 - pw / 2, 234, pw, 26, ptipo, r=13, trazo=1.3))
            c.append(t(x + 130, 252, txt, 12, 700, BLOQUE[ptipo][2] if ptipo != "blanco" else GRIS, "middle"))
    c.append(t(600, 300, "Bajo cada bloque: quién lo hace y con qué se entrena.", 13, 400, GRIS, "middle"))
    svg("piezas.svg", 1200, 330, c, "Los bloques de BLOQ_v0: ancla, bloques de área, enrutador y, más adelante, bloques de tarea")


def montaje():
    c = [t(600, 38, "la palabra elegida se añade al texto y se repite · los pesos de los bloques se fijan una vez, con el mensaje", 13, 400, GRIS, "middle"),
         flecha([(1090, 220), (1090, 52), (95, 52), (95, 218)], GRIS_C, discontinua=True)]
    # texto y primeras capas
    c += [caja(40, 220, 110, 70), t(95, 252, "Texto", 16, 700, NEGRO, "middle"), t(95, 272, "el mensaje", 12, 400, GRIS, "middle"),
          flecha([(150, 255), (186, 255)]),
          caja(190, 190, 150, 130, "base"), t(265, 240, "Ancla", 18, 700, BLOQUE["base"][2], "middle"),
          t(265, 262, "capas 0–7", 13, 400, BLOQUE["base"][2], "middle"), t(265, 280, "congeladas", 12, 400, BLOQUE["base"][2], "middle"),
          flecha([(340, 255), (376, 255)])]
    # el tramo
    c += [caja(380, 80, 420, 360, "area", r=16, trazo=1.6, discontinua=True, relleno="#f3f8ef"),
          t(590, 106, "CAPAS 8–27 · EN CADA UNA", 13, 700, VERDE_T, "middle", extra='letter-spacing="2"'),
          caja(400, 122, 380, 40), t(590, 147, "Atención · sin tocar", 14, 400, NEGRO, "middle")]
    filas = (("base", "FFN del ancla", False), ("area", "Bloque · cardiorrespiratorio", False), ("area", "Bloque · farmacología", False),
             ("area", "+ 9 bloques de área más", True))
    for j, (tipo, txt, disc) in enumerate(filas):
        y = 182 + j * 56
        c.append(caja(400, y, 210, 42, tipo, r=8, discontinua=disc))
        c.append(t(505, y + 26, txt, 13, 700, BLOQUE[tipo][2], "middle"))
        c.append(curva(610, y + 21, 646, 300))
        c.append(curva(380, 255, 397, y + 21))
    c += [caja(650, 250, 135, 100, "blanco", r=10), t(717, 282, "Mezcla", 16, 700, NEGRO, "middle"),
          t(717, 306, "ancla + w · Σ pᵢ Δᵢ", 14, 400, NEGRO, "middle"), t(717, 327, "en fp32", 12, 400, GRIS, "middle"),
          t(590, 425, "Δᵢ = bloqueᵢ − ancla · solo se calculan los k bloques elegidos", 12, 400, VERDE_T, "middle"),
          flecha([(785, 300), (815, 300), (815, 255), (826, 255)])]
    # últimas capas y salida
    c += [caja(830, 190, 150, 130, "base"), t(905, 240, "Ancla", 18, 700, BLOQUE["base"][2], "middle"),
          t(905, 262, "capas 28–35", 13, 400, BLOQUE["base"][2], "middle"), t(905, 280, "y cabeza", 12, 400, BLOQUE["base"][2], "middle"),
          flecha([(980, 255), (1016, 255)]),
          caja(1020, 220, 140, 70, "oscuro"), t(1090, 251, "Siguiente", 15, 700, "#ffffff", "middle"), t(1090, 271, "palabra", 15, 700, "#ffffff", "middle")]
    # enrutador
    c += [flecha([(95, 290), (95, 502), (176, 502)]),
          caja(180, 468, 400, 68, "router"), t(380, 496, "Enrutador", 16, 700, BLOQUE["router"][2], "middle"),
          t(380, 518, "lee el mensaje con cada bloque y elige k bloques y sus pesos pᵢ", 12, 400, BLOQUE["router"][2], "middle"),
          flecha([(580, 502), (717, 502), (717, 354)], BLOQUE["router"][1]),
          t(726, 470, "pᵢ", 14, 700, BLOQUE["router"][1])]
    c.append(leyenda(330, 578, (("base", "Congelado y común"), ("area", "Se entrena por área"), ("router", "Se calibra por tarea"))))
    svg("montaje.svg", 1200, 600, c, "Cómo funciona BLOQ_v0: los bloques de área se mezclan con el FFN del ancla en las capas 8 a 27")


def flujo():
    c = [caja(30, 60, 330, 330, "area", r=16, discontinua=True, relleno="#f3f8ef"),
         t(48, 88, "EN EL EQUIPO DE QUIEN TIENE LOS TEXTOS", 11, 700, VERDE_T, extra='letter-spacing="1"'),
         t(342, 108, "los textos nunca salen", 12, 700, BLOQUE["router"][1], "end")]

    def paso(x, y, w, n, color, titulo, script, lineas, tipo="blanco"):
        s = [caja(x, y, w, 150, tipo, r=12),
             f'<circle cx="{x + 26}" cy="{y + 28}" r="13" fill="{color}"/>', t(x + 26, y + 33, str(n), 14, 700, "#ffffff", "middle"),
             t(x + 48, y + 33, titulo, 16, 700, NEGRO if tipo != "oscuro" else "#ffffff"),
             t(x + 20, y + 62, script, 13, 700, color if tipo != "oscuro" else "#cfe8c0", fuente=MONO)]
        for k, ln in enumerate(lineas):
            s.append(t(x + 20, y + 88 + k * 19, ln, 13, 400, GRIS if tipo != "oscuro" else "#d5dbe3"))
        return "".join(s)

    # pila de bloques detrás del paso 1 (uno por área)
    c += [caja(62, 132, 280, 150, "area", r=12, trazo=1.2), caja(56, 126, 280, 150, "area", r=12, trazo=1.2)]
    c.append(paso(50, 120, 280, 1, VERDE_S, "Entrenar un bloque", "entrenar_experto.py",
                  ["textos de un área → ventanas,", "preguntas propias y KL al ancla", "~41 min en una H200"]))
    c += [caja(50, 290, 280, 82, "oscuro", r=12), t(70, 318, "experto/", 15, 700, "#ffffff", fuente=MONO),
          f'<rect x="72" y="332" width="11" height="11" rx="2" fill="#7cc05a"/>', t(92, 342, "pesos.safetensors (~6 GB)", 13, 400, "#d5dbe3"),
          f'<rect x="72" y="351" width="11" height="11" rx="2" fill="#c9cef3"/>', t(92, 361, "experto.json: la ficha", 13, 400, "#d5dbe3")]
    c.append(flecha([(330, 330), (392, 330), (392, 200), (406, 200)]))
    c.append(paso(410, 125, 240, 2, BLOQUE["router"][1], "Calibrar", "calibrar.py",
                  ["con los bloques que elijas:", "cuántos activar (k), su peso (w)", "y la temperatura (τ)"]))
    c.append(flecha([(650, 200), (686, 200)]))
    c.append(paso(690, 125, 240, 3, AZUL, "Empaquetar", "empaquetar.py",
                  ["carpeta de Hugging Face:", "pesos, código del modelo", "y ficha (README)"]))
    c.append(flecha([(930, 200), (966, 200)]))
    c.append(paso(970, 125, 200, 4, VERDE_S, "Usar", "transformers", ["from_pretrained(…,", "  trust_remote_code=True)", "evaluar.py mide"], tipo="oscuro"))
    c.append(t(790, 330, "× N bloques: cada uno se entrena por separado, cuando y donde su autor puede,", 13, 400, GRIS, "middle"))
    c.append(t(790, 352, "y se juntan sin reentrenar nada", 13, 400, GRIS, "middle"))
    svg("flujo.svg", 1200, 420, c, "Del texto al modelo: entrenar un bloque, calibrar, empaquetar y usar")


def resultados():
    c = [t(40, 52, "Acierto en las preguntas de las 11 áreas (%)", 17, 700, NEGRO),
         t(40, 74, "Fase 1 · preguntas tipo test de literatura médica abierta, en español e inglés", 13, 400, GRIS)]
    x0, ancho, maxv = 230, 330, 70.0
    for k in range(0, 71, 10):
        gx = x0 + ancho * k / maxv
        c += [f'<line x1="{gx:.1f}" y1="96" x2="{gx:.1f}" y2="262" stroke="#eef1f5"/>', t(gx, 282, str(k), 11, 400, GRIS, "middle")]
    filas = (("ALIA-40b", "sin afinar", 59.3, GRIS_C), ("Qwen3-8B", "el ancla, sola", 62.3, GRIS_C), ("BLOQ_v0", "ancla + 11 bloques", 64.2, VERDE_S))
    for j, (n, sub, v, col) in enumerate(filas):
        y = 104 + j * 54
        w = ancho * v / maxv
        c += [t(x0 - 14, y + 18, n, 14, 700, NEGRO, "end"), t(x0 - 14, y + 35, sub, 12, 400, GRIS, "end"),
              f'<path d="M {x0} {y + 4} H {x0 + w - 4:.1f} Q {x0 + w:.1f} {y + 4} {x0 + w:.1f} {y + 8} V {y + 32} Q {x0 + w:.1f} {y + 36} {x0 + w - 4:.1f} {y + 36} H {x0} Z" fill="{col}"/>',
              t(x0 + w + 8, y + 26, f"{v:.1f}".replace(".", ","), 14, 700, NEGRO)]
    c.append(f'<line x1="{x0}" y1="96" x2="{x0}" y2="262" stroke="{GRIS}"/>')
    c.append(t(40, 312, "BLOQ_v0 − ancla: +2,0 puntos [IC 95 %: +1,2, +2,7]", 13, 700, VERDE_T))
    # coste
    X = 640
    c += [f'<line x1="{X - 20}" y1="40" x2="{X - 20}" y2="330" stroke="{LINEA}"/>',
          t(X + 10, 52, "Coste de entrenar un área (horas de GPU)", 17, 700, NEGRO),
          t(X + 10, 74, "Un solo tema (ciencias básicas), el mismo texto (~20 M tokens)", 13, 400, GRIS)]
    x0, ancho, maxv = X + 200, 300, 8.0
    for k in range(0, 9, 2):
        gx = x0 + ancho * k / maxv
        c += [f'<line x1="{gx:.1f}" y1="96" x2="{gx:.1f}" y2="208" stroke="#eef1f5"/>', t(gx, 228, str(k), 11, 400, GRIS, "middle")]
    for j, (n, sub, v, col) in enumerate((("LoRA de ALIA-40b", "de un solo tema, con KL", 7.10, GRIS_C), ("Bloque de área", "sobre Qwen3-8B", 0.70, VERDE_S))):
        y = 104 + j * 54
        w = ancho * v / maxv
        c += [t(x0 - 14, y + 18, n, 14, 700, NEGRO, "end"), t(x0 - 14, y + 35, sub, 12, 400, GRIS, "end"),
              f'<path d="M {x0} {y + 4} H {x0 + w - 4:.1f} Q {x0 + w:.1f} {y + 4} {x0 + w:.1f} {y + 8} V {y + 32} Q {x0 + w:.1f} {y + 36} {x0 + w - 4:.1f} {y + 36} H {x0} Z" fill="{col}"/>',
              t(x0 + w + 8, y + 26, f"{v:.2f}".replace(".", ","), 14, 700, NEGRO)]
    c.append(f'<line x1="{x0}" y1="96" x2="{x0}" y2="208" stroke="{GRIS}"/>')
    c += [t(X + 10, 262, "≈ 10 veces menos", 22, 800, VERDE_T),
          t(X + 10, 288, "Lo que gana cada uno sobre su propia base en ese tema:", 13, 400, GRIS),
          t(X + 10, 308, "bloque +2,2 · LoRA +0,0 (en español: +5,5 · +0,9)", 13, 400, GRIS)]
    svg("resultados.svg", 1200, 345, c, "Resultados medidos: acierto en las áreas y coste de entrenar un área")


def al_dia():
    c = []

    def torre(x, titulo, pisos, nuevo=None):
        s = [t(x + 110, 52, titulo, 15, 700, AZUL, "middle")]
        y = 300
        for tipo, txt in pisos:
            y -= 52
            s.append(ladrillo(x, y, 220, 40, tipo, txt, tam=13, discontinua=False))
            if txt == nuevo:
                s.append(f'<rect x="{x - 3}" y="{y - 11}" width="226" height="54" rx="9" fill="none" stroke="{VERDE_S}" stroke-width="2.2"/>')
        return "".join(s)

    uso = (("base", "Ancla · Qwen3-8B"), ("area", "Guías de 2024"), ("router", "Enrutador"))
    c.append(torre(40, "Modelo en uso", uso))
    c.append(t(296, 200, "+", 34, 700, AZUL, "middle"))
    c += [t(430, 52, "Bloque nuevo", 15, 700, AZUL, "middle"), ladrillo(320, 180, 220, 44, "area", "Guía de 2027", tam=14),
          t(430, 254, "entrenado en casa", 12, 400, GRIS, "middle"), t(430, 272, "con el texto nuevo", 12, 400, GRIS, "middle"),
          flecha([(560, 200), (600, 200)])]
    c.append(torre(615, "El mismo modelo, al día", (("base", "Ancla · Qwen3-8B"), ("area", "Guías de 2024"), ("area", "Guía de 2027"), ("router", "Enrutador")), nuevo="Guía de 2027"))
    c += [f'<line x1="870" y1="40" x2="870" y2="300" stroke="{LINEA}"/>', t(1030, 52, "Retirar un bloque", 15, 700, AZUL, "middle"),
          ladrillo(920, 248, 220, 40, "base", "Ancla · Qwen3-8B", tam=13), ladrillo(920, 196, 220, 40, "area", "Guías de 2024", tam=13),
          ladrillo(950, 110, 220, 40, "area", "Textos retirados", tam=13, discontinua=True, opac=0.55),
          flecha([(1040, 186), (1040, 160)], BLOQUE["router"][1]),
          t(1030, 92, "sale con todo lo que aprendió", 12, 400, BLOQUE["router"][1], "middle")]
    c.append(t(600, 336, "No se rehace nada: se añade o se quita un bloque. El enrutador se vuelve a calibrar en minutos.", 13, 400, GRIS, "middle"))
    svg("al_dia.svg", 1200, 360, c, "Ponerse al día y retirar datos sin rehacer el modelo")


def espanol():
    def panel(X, titulo, sub, filas, maxv, paso, nota):
        c = [t(X, 52, titulo, 17, 700, NEGRO), t(X, 74, sub, 13, 400, GRIS)]
        x0, ancho = X + 190, 300
        y_fin = 96 + len(filas) * 50 + 4
        for k in range(0, int(maxv) + 1, paso):
            gx = x0 + ancho * k / maxv
            c += [f'<line x1="{gx:.1f}" y1="96" x2="{gx:.1f}" y2="{y_fin}" stroke="#eef1f5"/>', t(gx, y_fin + 18, str(k), 11, 400, GRIS, "middle")]
        for j, (n, sub_, v, col) in enumerate(filas):
            y = 100 + j * 50
            w = ancho * v / maxv
            c += [t(x0 - 14, y + 16, n, 14, 700, NEGRO, "end"), t(x0 - 14, y + 32, sub_, 12, 400, GRIS, "end"),
                  f'<path d="M {x0} {y + 4} H {x0 + w - 4:.1f} Q {x0 + w:.1f} {y + 4} {x0 + w:.1f} {y + 8} V {y + 30} Q {x0 + w:.1f} {y + 34} {x0 + w - 4:.1f} {y + 34} H {x0} Z" fill="{col}"/>',
                  t(x0 + w + 8, y + 24, f"{v:.1f}".replace(".", ","), 14, 700, NEGRO)]
        c.append(f'<line x1="{x0}" y1="96" x2="{x0}" y2="{y_fin}" stroke="{GRIS}"/>')
        c.append(t(X, y_fin + 52, nota, 13, 700, VERDE_T))
        return c

    c = panel(40, "Test de las 11 áreas, en español (%)", "Fase 1 · 4.487 preguntas tipo test de literatura médica abierta",
              (("ALIA-40b", "sin afinar", 58.6, GRIS_C), ("Qwen3-8B", "el ancla, sola", 59.8, GRIS_C),
               ("Qwen3-8B + LoRA", "mismos textos", 61.8, GRIS_C), ("BLOQ_v0", "ancla + 11 bloques", 63.0, VERDE_S)),
              70.0, 10, "BLOQ_v0 − ancla: +3,1 puntos [IC 95 %: +2,1, +4,1]")
    c.append(f'<line x1="620" y1="40" x2="620" y2="350" stroke="{LINEA}"/>')
    c += panel(650, "HEAD-QA en español (%)", "Benchmark externo: 2.742 preguntas de exámenes MIR, EIR, FIR y otros",
               (("Qwen3-8B + LoRA", "mismos textos", 67.8, GRIS_C), ("ALIA-40b", "sin afinar", 70.5, GRIS_C),
                ("Qwen3-8B", "el ancla, sola", 71.0, GRIS_C), ("BLOQ_v0", "ancla + 11 bloques", 73.7, VERDE_S)),
               80.0, 20, "BLOQ_v0 − ancla: +2,7 puntos [IC 95 %: +1,6, +3,9]")
    c.append(t(600, 378, "ALIA-40b + LoRA de las 11 áreas (50,4 y 52,4) no aparece: se entrenó sin KL y salió rota.", 12, 400, GRIS, "middle"))
    svg("espanol.svg", 1200, 400, c, "En español, BLOQ_v0 acierta más que Qwen3-8B, Qwen3-8B con LoRA y ALIA-40b")


if __name__ == "__main__":
    cabecera(); piezas(); montaje(); flujo(); resultados(); espanol(); al_dia()
