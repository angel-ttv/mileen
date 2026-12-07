"""Mileen: examen diario de Jarvis.

Pegas preguntas con su respuesta correcta (las de Muse, por ejemplo), Jarvis
contesta TODAS solo y se califica. Las preguntas NUNCA se usan para
entrenarlo: si se las aprende de memoria, la calificación ya no mide nada.

Formatos que entiende (se pueden mezclar):
    P: ¿Cuál es la capital de Francia?
    R: París

    Pregunta: ¿En qué estado está Cancún?
    Respuesta: Quintana Roo

    ¿Quién escribió el Quijote? | Miguel de Cervantes

Calificación: es correcta si en la respuesta de Jarvis aparecen al menos el
60% de las palabras importantes de la respuesta correcta (sin acentos ni
mayúsculas). Así "Es París, la capital" cuenta para "París".
"""
import re
import unicodedata

VACIAS = set("""el la los las un una unos unas de del al a en y o u e que es
son fue era por para con sin se su sus lo le les mi tu como mas muy""".split())


def _plano(texto):
    t = unicodedata.normalize("NFD", (texto or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", t).split()


def leer_preguntas(texto):
    """Texto pegado -> [(pregunta, respuesta)]."""
    pares, pregunta = [], None
    for linea in (texto or "").splitlines():
        linea = linea.strip()
        if not linea:
            continue
        linea = re.sub(r"^\s*\d+\s*[.)-]\s*", "", linea)       # "1. " "2) "
        m = re.match(r"(?i)^(p|pregunta)\s*[:.-]\s*(.+)$", linea)
        if m:
            pregunta = m.group(2).strip()
            continue
        m = re.match(r"(?i)^(r|respuesta|resp)\s*[:.-]\s*(.+)$", linea)
        if m and pregunta:
            pares.append((pregunta, m.group(2).strip()))
            pregunta = None
            continue
        if "|" in linea:
            p, _, r = linea.partition("|")
            if p.strip() and r.strip():
                pares.append((p.strip(), r.strip()))
    return pares


def calificar(respuesta_jarvis, correcta):
    importantes = [w for w in _plano(correcta) if w not in VACIAS] \
        or _plano(correcta)
    if not importantes:
        return False
    dijo = set(_plano(respuesta_jarvis))
    hallados = sum(1 for w in importantes if w in dijo)
    return hallados / len(importantes) >= 0.6
