"""Mileen: herramientas de Jarvis (function calling).

Jarvis todavía inventa cuando le preguntan la hora, cuentas o el clima. Aquí
se detecta qué le piden y se contesta con el dato EXACTO:

    🕐 hora y fecha      con la hora del celular de la persona
    🧮 calculadora       "¿cuánto es 15% de 1200?", "25 por 4", "raíz de 81"
    📍 ¿dónde estoy?     solo si la persona dio permiso de ubicación
    🌤️ clima             Open-Meteo (gratis, sin llave), por ubicación o ciudad

Nada de esto se guarda ni se aprende: son datos del momento y de la persona.

    usar("¿qué hora es?", {"hora": "2026-12-08T07:55:00-05:00"})
    -> {"respuesta": "Son las 7:55 de la mañana.", "herramienta": "hora", ...}
"""
import ast
import json
import math
import operator
import re
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

AGENTE = "Jarvis-Mileen/1.0 (IA hecha desde cero; github.com/angel-ttv/mileen)"
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def _plano(texto):
    t = unicodedata.normalize("NFD", (texto or "").lower())
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def _json(url, tiempo=6):
    pedido = urllib.request.Request(url, headers={"User-Agent": AGENTE})
    with urllib.request.urlopen(pedido, timeout=tiempo) as r:
        return json.loads(r.read().decode("utf-8"))


# ---------------------------------------------------------------- hora y fecha
_HORA = re.compile(r"\b(que hora(s)? (es|son)|dime la hora|la hora por favor|"
                   r"me (das|dices) la hora|hora (es|tienes))\b")
_FECHA = re.compile(r"\b(que (dia|fecha) es( hoy)?|a (cuantos|que) estamos|"
                    r"fecha de hoy|dia de hoy|en que (dia|mes|ano) estamos|"
                    r"que dia (es )?manana|que dia fue ayer)\b")


def _ahora(ctx):
    """La hora de la persona (la manda su celular). Si no viene, la de Cancún."""
    try:
        return datetime.fromisoformat(str(ctx.get("hora")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return datetime.now(timezone(timedelta(hours=-5)))


def _hora_bonita(d):
    h, m = d.hour, d.minute
    h12 = h % 12 or 12
    parte = ("de la madrugada" if h < 6 else "de la mañana" if h < 12
             else "de la tarde" if h < 19 else "de la noche")
    if h == 0 and m == 0:
        return "Es medianoche."
    if h == 12 and m == 0:
        return "Es mediodía."
    verbo = "Es la" if h12 == 1 else "Son las"
    return f"{verbo} {h12}:{m:02d} {parte}."


def _fecha_bonita(d):
    return f"{DIAS[d.weekday()]} {d.day} de {MESES[d.month - 1]} de {d.year}"


def hora_fecha(plano, ctx):
    if _HORA.search(plano):
        return _hora_bonita(_ahora(ctx))
    if _FECHA.search(plano):
        d = _ahora(ctx)
        if "manana" in plano:
            return f"Mañana es {_fecha_bonita(d + timedelta(days=1))}."
        if "ayer" in plano:
            return f"Ayer fue {_fecha_bonita(d - timedelta(days=1))}."
        return f"Hoy es {_fecha_bonita(d)}."
    return None


# ----------------------------------------------------------------- calculadora
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"sqrt": math.sqrt}
_PALABRAS = [(r"\bmas\b", "+"), (r"\bmenos\b", "-"), (r"\b(por|x)\b", "*"),
             (r"\b(entre|dividido (entre|por|en))\b", "/"), (r"×", "*"), (r"÷", "/"),
             (r"\bal cuadrado\b", "**2"), (r"\bal cubo\b", "**3"),
             (r"\b(elevado a( la)?)\b", "**"), (r"\^", "**")]
_PIDE_CUENTA = re.compile(r"\b(cuanto (es|son|da|sale)|calcula|resultado de|"
                          r"cuanto me sale|cuanto seria|resuelve)\b")


def _evaluar(nodo):
    if isinstance(nodo, ast.Expression):
        return _evaluar(nodo.body)
    if isinstance(nodo, ast.Constant) and isinstance(nodo.value, (int, float)):
        return nodo.value
    if isinstance(nodo, ast.BinOp) and type(nodo.op) in _OPS:
        a, b = _evaluar(nodo.left), _evaluar(nodo.right)
        if isinstance(nodo.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
            raise ValueError("muy grande")
        return _OPS[type(nodo.op)](a, b)
    if isinstance(nodo, ast.UnaryOp) and type(nodo.op) in _OPS:
        return _OPS[type(nodo.op)](_evaluar(nodo.operand))
    if (isinstance(nodo, ast.Call) and isinstance(nodo.func, ast.Name)
            and nodo.func.id in _FUNCS and len(nodo.args) == 1):
        return _FUNCS[nodo.func.id](_evaluar(nodo.args[0]))
    raise ValueError("no es una cuenta")


def _numero_bonito(x):
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
        x = int(x)
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.4f}".rstrip("0").rstrip(".")


def calculadora(plano):
    t = plano.replace(",", "")                 # 1,200 -> 1200
    # Porcentajes: "15% de 1200", "el 15 por ciento de 1200"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(%|por ?ciento)\s*(de|del)\s*(\d+(?:\.\d+)?)", t)
    if m:
        p, base = float(m.group(1)), float(m.group(4))
        return f"El {_numero_bonito(p)}% de {_numero_bonito(base)} es {_numero_bonito(p * base / 100)}."
    m = re.search(r"raiz (cuadrada )?de (\d+(?:\.\d+)?)", t)
    if m:
        n = float(m.group(2))
        return f"La raíz cuadrada de {_numero_bonito(n)} es {_numero_bonito(math.sqrt(n))}."
    # Cuentas: "cuánto es 25 por 4", "12*(3+4)", "100 entre 8"
    for patron, cambio in _PALABRAS:
        t = re.sub(patron, cambio, t)
    candidatos = re.findall(r"[\d\.\s\+\-\*/\(\)%]+", t)
    expr = max(candidatos, key=len, default="").strip() if candidatos else ""
    if (not re.search(r"\d\s*(\*\*|[\+\-\*/%])\s*[\d\(]", expr)
            or (not _PIDE_CUENTA.search(plano) and len(expr) < len(t.strip()) * 0.6)):
        return None                            # no parece una cuenta
    try:
        resultado = _evaluar(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return "No se puede dividir entre cero 🙃"
    except (SyntaxError, ValueError, TypeError, OverflowError):
        return None
    bonita = expr.replace("**", "^").replace("*", "×").replace("/", "÷")
    bonita = re.sub(r"\s+", " ", bonita)
    return f"{bonita} = {_numero_bonito(resultado)}"


# --------------------------------------------------------- ubicación y clima
_DONDE = re.compile(r"\b(donde estoy|en que (ciudad|lugar|estado|pais) estoy|"
                    r"mi ubicacion|cual es mi ciudad)\b")
_CLIMA = re.compile(r"\b(clima|el tiempo (hoy|manana|en)|temperatura|va a llover|"
                    r"esta lloviendo|llovera|hace (calor|frio)|pronostico)\b")
_CODIGOS = {0: "despejado ☀️", 1: "casi despejado 🌤️", 2: "parcialmente nublado ⛅",
            3: "nublado ☁️", 45: "con niebla 🌫️", 48: "con niebla 🌫️",
            51: "con llovizna ligera 🌦️", 53: "con llovizna 🌦️", 55: "con llovizna fuerte 🌧️",
            61: "con lluvia ligera 🌦️", 63: "con lluvia 🌧️", 65: "con lluvia fuerte 🌧️",
            80: "con chubascos 🌦️", 81: "con chubascos 🌧️", 82: "con chubascos fuertes ⛈️",
            95: "con tormenta ⛈️", 96: "con tormenta y granizo ⛈️", 99: "con tormenta y granizo ⛈️"}
SIN_PERMISO = ("Para saber dónde estás necesito permiso de ubicación: abre ☰ → "
               "⚙️ Ajustes y prende 📍 Ubicación. No la guardo ni la aprendo.")


def _coords(ctx):
    try:
        lat, lon = float(ctx.get("lat")), float(ctx.get("lon"))
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat, lon
    except (TypeError, ValueError):
        pass
    return None


def lugar(lat, lon):
    """Ciudad, estado y país de unas coordenadas (OpenStreetMap)."""
    j = _json("https://nominatim.openstreetmap.org/reverse?" + urllib.parse.urlencode(
        {"lat": lat, "lon": lon, "format": "json", "zoom": 10, "accept-language": "es"}))
    a = j.get("address", {})
    ciudad = a.get("city") or a.get("town") or a.get("village") or a.get("municipality")
    partes = [p for p in (ciudad, a.get("state"), a.get("country")) if p]
    return ", ".join(dict.fromkeys(partes)) or j.get("display_name")


def _ciudad_en_texto(texto):
    m = re.search(r"\b(?:en|de|para)\s+([A-ZÁÉÍÓÚÑ][\wáéíóúñ]+(?:\s+(?:de(?:l)?\s+)?[A-ZÁÉÍÓÚÑ][\wáéíóúñ]+)*)",
                  texto)
    return m.group(1) if m else None


def clima(lat, lon, nombre):
    j = _json("https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 1,
        "current": "temperature_2m,apparent_temperature,weather_code",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max"}))
    c, d = j["current"], j["daily"]
    cielo = _CODIGOS.get(c.get("weather_code"), "")
    lluvia = (d.get("precipitation_probability_max") or [None])[0]
    texto = (f"En {nombre} hay {round(c['temperature_2m'])} °C"
             f" (se sienten {round(c['apparent_temperature'])} °C)"
             + (f", {cielo}" if cielo else "") + ". "
             f"Hoy: máxima de {round(d['temperature_2m_max'][0])} °C y mínima de "
             f"{round(d['temperature_2m_min'][0])} °C")
    if lluvia is not None:
        texto += f", con {lluvia}% de probabilidad de lluvia"
    return texto + "."


def ubicacion_clima(texto, plano, ctx):
    pide_donde, pide_clima = bool(_DONDE.search(plano)), bool(_CLIMA.search(plano))
    if not (pide_donde or pide_clima):
        return None, None
    coords = _coords(ctx)
    if pide_clima:
        ciudad = _ciudad_en_texto(texto)
        if ciudad:                              # "¿clima en Mérida?"
            j = _json("https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
                {"name": ciudad, "count": 1, "language": "es"}))
            if j.get("results"):
                r = j["results"][0]
                nombre = ", ".join(p for p in (r.get("name"), r.get("admin1")) if p)
                return clima(r["latitude"], r["longitude"], nombre), "https://open-meteo.com"
        if not coords:
            return ("Dime de qué ciudad (ej. «clima en Cancún») o prende 📍 Ubicación "
                    "en ⚙️ Ajustes para darte el clima de donde estás."), None
        try:
            nombre = (lugar(*coords) or "tu zona").split(",")[0]
        except Exception:                   # OpenStreetMap ocupado: igual da el clima
            nombre = "tu zona"
        return clima(*coords, nombre), "https://open-meteo.com"
    if not coords:
        return SIN_PERMISO, None
    donde = lugar(*coords)
    return (f"Estás en {donde} 📍" if donde else "No pude saber en qué ciudad estás."), \
        "https://www.openstreetmap.org"


# ------------------------------------------------------------ sobre Jarvis
# Preguntas sobre el propio Jarvis: su cerebro de 335 M todavía no sabe
# contestarlas y antes buscaba "api usas" en Wikipedia (salía Zadarma).
# Respuestas fijas y honestas.
_A_JARVIS = re.compile(r"\b(tu|tus|te|ti|eres|usas|tienes|sabes|puedes|sirves|funcionas|"
                       r"estas|jarvis|contigo|haces|hiciste|hicieron|programaron|creo|creaste)\b")
SOBRE_MI = [
    (re.compile(r"\b(api|apis|motor|chat ?gpt|openai|gemini|claude|llama|deepseek|"
                r"que modelo|que ia)\b"),
     "No uso la API de ninguna otra IA: mi cerebro es propio, entrenado desde cero. "
     "Para datos consulto la Wikipedia, y para el clima, Open-Meteo."),
    (re.compile(r"\b(memoria|recuerdas|recordar|acuerdas|olvidas)\b"),
     "Sí 🙂 Recuerdo lo que platicamos en esta conversación (se guarda en tu celular, "
     "en ☰ la puedes volver a abrir). No recuerdo pláticas de otras personas."),
    (re.compile(r"\b(capacidad|que (sabes|puedes) hacer|para que sirves|que haces|"
                r"que puedes|en que me (ayudas|puedes ayudar))\b"),
     "Puedo platicar (todavía estoy aprendiendo 😅), buscar datos en la Wikipedia, "
     "decirte la hora y la fecha, hacer cuentas y darte el clima. Si quieres que "
     "investigue algo, toca 🔍."),
    (re.compile(r"\b(programacion|como funcionas|como te (hicieron|crearon|programaron)|"
                r"quien te (hizo|creo|programo|entreno)|de que estas hecho|que eres|"
                r"quien eres|tu codigo|como fuiste)\b"),
     "Soy Jarvis, una IA hecha desde cero en México por Ángel. Mi cerebro es un "
     "modelo de lenguaje propio (tipo GPT, pero chiquito), escrito en Python y "
     "entrenado con la Wikipedia y textos de internet en español. En esta página "
     "platicas con mi versión de 335 millones de parámetros; ya estoy entrenando "
     "una de 1,280 millones."),
    (re.compile(r"^\s*(y )?(como estas|como te va|que tal estas|como andas|como te sientes)"),
     "¡Bien! Aprendiendo un poquito más cada día 🙂 ¿Y tú?"),
]


def sobre_jarvis(plano):
    if not _A_JARVIS.search(plano):
        return None
    for patron, respuesta in SOBRE_MI:
        if patron.search(plano):
            return respuesta
    return None


# ------------------------------------------------------------------ la entrada
def usar(texto, ctx=None):
    """Si el mensaje pide una herramienta, la usa. Si no, regresa None."""
    ctx = ctx or {}
    plano = _plano(texto)
    plano = re.sub(r"[¿?¡!.,]", " ", plano)
    respuesta = sobre_jarvis(plano)
    if respuesta:
        return {"respuesta": respuesta, "herramienta": "jarvis", "fuente": None}
    respuesta = hora_fecha(plano, ctx)
    if respuesta:
        return {"respuesta": respuesta, "herramienta": "hora", "fuente": None}
    try:
        respuesta, fuente = ubicacion_clima(texto, plano, ctx)
    except Exception:                           # internet caído: que no truene
        respuesta, fuente = "No pude consultar eso ahorita, intenta en un momento.", None
    if respuesta:
        usada = {"respuesta": respuesta, "herramienta": "lugar", "fuente": fuente}
        if respuesta.startswith("Dime de qué ciudad"):
            usada["falta"] = "ciudad"         # la siguiente respuesta es la ciudad
        return usada
    respuesta = calculadora(plano)
    if respuesta:
        return {"respuesta": respuesta, "herramienta": "calculadora", "fuente": None}
    return None


# ---------------------------------------------------------------- personalidad
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿️]+")
_FRASE = re.compile(r"(.+?[.!?])(\s|$)")


def estilo(respuesta, ajustes=None):
    """Aplica los ajustes de la persona a lo que contesta Jarvis (no a lo que
    aprende): respuestas cortas, sin emojis, saludo con su nombre."""
    ajustes = ajustes or {}
    r = (respuesta or "").strip()
    if not r:
        return r
    if ajustes.get("largo") == "corto":
        m = _FRASE.match(r)
        if m:
            r = m.group(1)
    nombre = str(ajustes.get("nombre") or "").strip()[:30]
    if nombre and re.match(r"(?i)^¡?(hola|buenas|buenos)\b", r) and nombre.lower() not in r.lower():
        r = re.sub(r"(?i)^(¡?(?:hola|buenas noches|buenas tardes|buenos días|buenas))",
                   lambda m: f"{m.group(1)}, {nombre}", r, count=1)
    if ajustes.get("tono") == "formal":
        r = re.sub(r"(?i)\b(ja){2,}\b|\bjeje\b|\bxd\b", "", r)
        r = re.sub(r"(?i)\bqué onda\b", "Hola", r)
    if ajustes.get("emojis") is False:
        r = _EMOJI.sub("", r)
    return re.sub(r"\s{2,}", " ", r).strip() or respuesta
