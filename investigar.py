"""Mileen: Jarvis investiga lo que no sabe.

    from investigar import es_pregunta, investigar
    if es_pregunta("¿Qué es Python?"):
        r = investigar("¿Qué es Python?")
        # {"respuesta": "Python es un lenguaje...", "fuente": "https://...",
        #  "texto": "<todo lo que leyó, para que lo aprenda>"}

Orden (voz_jarvis.py revisa antes su libreta, ver Libreta):
  1. La Wikipedia en español (gratis, sin clave).
  2. Si ahí no está, DuckDuckGo (gratis, sin clave; librería ddgs).
  3. Si nada funciona, regresa None y Jarvis contesta como siempre.

Lo que encuentra se guarda en mis_textos/investigado.txt para que el Jarvis
grande lo aprenda de verdad en su siguiente vuelta de la GPU. Ojo: por ahora
la respuesta es el texto que encontró, no palabras de Jarvis.
"""
import difflib
import json
import os
import re
import threading
import time
import unicodedata
import urllib.parse
import urllib.request

AGENTE = "JarvisMileen/1.0 (https://github.com/angel-ttv/mileen)"
TIEMPO = 8          # segundos máximos por consulta
MAX_RESPUESTA = 300  # letras de la respuesta que se dice en voz alta
ORACIONES = 2        # la respuesta: solo las primeras oraciones (el texto
                     # completo se guarda para que lo aprenda)

# Preguntas que piden un dato (no plática): "qué es", "quién fue", etc.
_PREGUNTA = re.compile(
    r"^\s*¿?\s*(?:oye|jarvis|dime|sabes)?[\s,]*"
    r"(investiga(?:r|me)?|busca(?:r|me)?|cu[aá]les\s+son|"
    r"de\s+qu[eé]\s+(?:est[aá]n?|es|son)\s+(?:hech|compuest|formad)\w*|"
    r"qu[eé]\s+(?:es|son|era|fue|significa|quiere decir)|"
    r"qui[eé]n(?:es)?\s+(?:es|son|era|fue|fueron|invent[oó]|cre[oó]|descubri[oó])|"
    r"cu[aá]ndo|d[oó]nde\s+(?:est[aá]|queda|es|naci[oó])|"
    r"c[oó]mo\s+(?:funciona|se\s+hace|se\s+dice)|"
    r"para\s+qu[eé]\s+sirve|cu[aá]l\s+es|cu[aá]nt[oa]s?\s+)\b",
    re.IGNORECASE)

# Palabras de pregunta que se quitan para buscar solo el tema.
_RELLENO = re.compile(
    r"^\s*¿?\s*(?:oye|jarvis|dime|por\s+favor|me\s+puedes|puedes|sabes)?[\s,]*"
    r"(?:investiga(?:r|me)?|busca(?:r|me)?|cu[aá]les\s+son|"
    r"de\s+qu[eé]\s+(?:est[aá]n?|es|son)\s+(?:hech|compuest|formad)\w*|"
    r"qu[eé]\s+(?:es|son|era|fue|significa|quiere decir)|"
    r"qui[eé]n(?:es)?\s+(?:es|son|era|fue|fueron|invent[oó]|cre[oó]|"
    r"descubri[oó]|escribi[oó]|pint[oó])|"
    r"para\s+qu[eé]\s+sirve|cu[aá]l\s+es)?\s*(?:un|una|el|la|los|las|lo)?\s+",
    re.IGNORECASE)


# Preguntas sobre Jarvis o sobre quien platica: esas las contesta él.
_SOBRE_JARVIS = re.compile(
    r"\b(jarvis|mileen|t[uú]|tu|tus|te|ti|eres|est[aá]s|yo|mi|mis|me|"
    r"estoy|soy|tengo|quiero|puedo|cuenta|cuentas|contar|cuentame)\b",
    re.IGNORECASE)


# Palabras de plática normal: si el mensaje es puro de estas, no es un tema.
PLATICA = set("""hola holi buenas buenos dias tardes noches hey saludos que onda
tal bien mal muy gracias muchas adios bye chao nos vemos hasta luego me voy
dormir si no ok okay va sale claro perfecto jaja jajaja jeje xd lol nada
cansado cansada sueno feliz triste aburrido aburrida enojado enojada mas o
menos todo aqui trabajando y tu usted ah oh eh mmm aja simon nel exacto
bueno pues entonces otra vez listo ya de acuerdo genial super excelente
igualmente tambien porfa por favor perdon disculpa ayuda ayudame
el la los las lo un una unos unas de del en con a al mi mis tu tus su sus se
te le que como estas esta estoy eres soy sabes quiero puedes hacer haces
tienes dia hoy ahorita rato vez poco mucho algo""".split())


def _plano(texto):
    t = unicodedata.normalize("NFD", (texto or "").lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"[^a-z0-9ñ ]+", " ", t).split()


_INTERROGATIVA = re.compile(
    r"^\s*¿?\s*(qu[eé]|qui[eé]n(es)?|c[oó]mo|cu[aá]l(es)?|d[oó]nde|"
    r"cu[aá]ndo|cu[aá]nt[oa]s?|por\s*qu[eé])\b", re.IGNORECASE)


def es_fragmento(texto):
    """'QUE NACIO PRIMERO' sin signo de pregunta: la gente a veces escribe la
    pregunta en pedazos. Es el principio de una pregunta que va a seguir."""
    texto = (texto or "").strip()
    palabras = _plano(texto)
    return (bool(_INTERROGATIVA.match(texto)) and "?" not in texto
            and len(palabras) <= 4 and not es_pregunta(texto)
            and not all(w in PLATICA for w in palabras)   # 'que onda', 'como estas'
            and not _SOBRE_JARVIS.search(texto))


def juntar_pedazos(texto, anterior):
    """Si lo anterior era el principio de una pregunta, la pregunta completa:
    'QUE NACIO PRIMERO' + 'EL HUEVO O LA GALLINA'. Si no, None."""
    if anterior and es_fragmento(anterior) and len(_plano(texto)) <= 8:
        return f"{anterior.strip()} {texto.strip()}"
    return None


def es_tema(texto, jarvis_pregunto=False):
    """'Python', 'fotosíntesis', 'Benito Juárez': un tema suelto (1 a 4
    palabras) que no es plática ni respuesta a algo que Jarvis preguntó."""
    palabras = _plano(texto)
    if not palabras or len(palabras) > 4 or jarvis_pregunto:
        return False
    if es_fragmento(texto):      # principio de pregunta, no un tema
        return False
    if _SOBRE_JARVIS.search(texto or ""):
        return False
    return not all(w in PLATICA for w in palabras)


def parecido(texto, candidatos):
    """Si el tema es casi igual (error de dedo) a algo de la plática o de la
    libreta, regresa ese algo: 'phyton' -> 'Python'. Si es igual, None."""
    k = llave(texto)
    if len(k) < 4:
        return None
    por_llave = {}
    for c in candidatos:
        kc = llave(c)
        if len(kc) >= 4 and (kc not in por_llave or tema(c)[:1].isupper()):
            por_llave[kc] = tema(c)        # mejor con mayúscula: "Python"
    if k in por_llave:
        return None                       # lo escribió bien
    hallado = difflib.get_close_matches(k, list(por_llave), n=1, cutoff=0.8)
    return por_llave[hallado[0]] if hallado else None


def es_si(texto):
    p = _plano(texto)
    return bool(p) and p[0] in {"si", "simon", "exacto", "aja", "claro",
                                 "eso", "correcto", "yes", "sip", "ok", "va"}


def es_no(texto):
    p = _plano(texto)
    return bool(p) and p[0] in {"no", "nel", "nop", "nope"}


# "Quisiera saber cosas de Quintana Roo", "háblame de Python", "cuéntame
# sobre los mayas", "¿qué sabes de Frida Kahlo?": piden un tema aunque tengan
# palabras como "quiero" o "me" (que normalmente son plática).
_QUIERO_SABER = re.compile(
    r"^\s*¿?\s*(?:oye|jarvis|hola)?[\s,]*(?:(?:yo\s+)?(?:quisiera|quiero|me\s+gustar[ií]a|"
    r"necesito|puedes|podr[ií]as)\s+(?:saber|conocer|aprender|que\s+me\s+(?:digas|cuentes|hables))|"
    r"h[aá]blame|cu[eé]ntame|expl[ií]came|qu[eé]\s+sabes|dame\s+(?:informaci[oó]n|datos))"
    r"\s+(?:algo\s+|m[aá]s\s+|cosas\s+|un\s+poco\s+|informaci[oó]n\s+|datos\s+)*"
    r"(?:de|del|sobre|acerca\s+de)\s+(?P<tema>.+)$", re.IGNORECASE)


def _quiere_saber(texto):
    """'Quisiera saber cosas de Quintana Roo' -> 'Quintana Roo' (o None)."""
    m = _QUIERO_SABER.match(texto or "")
    if not m:
        return None
    tema_ = m.group("tema").strip(" ¿?¡!.,;:\"'")
    if not tema_ or re.fullmatch(r"(?i)(ti|t[uú]|jarvis|vos|usted)(\s+mismo)?", tema_):
        return None                        # "háblame de ti": es sobre Jarvis
    return tema_


def es_pregunta(texto):
    """¿Esto pide un dato que hay que investigar?"""
    texto = texto or ""
    if _quiere_saber(texto):
        return True
    return bool(_PREGUNTA.search(texto)) and not _SOBRE_JARVIS.search(texto)


_SEGUIR = re.compile(r"^\s*¿?\s*y\s+(?:(?:el|la|los|las|lo|un|una)\s+)?(.+?)[\s?!.]*$",
                     re.IGNORECASE)


def seguimiento(texto, pregunta_anterior):
    """'¿Y las estrellas?' justo después de '¿De qué está compuesto el sol?'
    -> 'estrellas' (sin el 'y las', que hacía que la Wikipedia encontrara
    el canal de TV 'Las Estrellas').
    None si no es una pregunta de seguimiento."""
    if not pregunta_anterior or not es_pregunta(pregunta_anterior) \
            or _SOBRE_JARVIS.search(texto or ""):
        return None
    # '¿Y su población?' / '¿Cuál es su capital?' después de '¿Qué es
    # Cancún?' -> 'población de Cancún' (el "su" es lo de antes).
    m = _SU.search(texto or "")
    if m:
        anterior = tema(pregunta_anterior)
        if anterior and len(anterior.split()) <= 5:
            return f"{m.group(1).strip()} de {anterior}"
    m = _SEGUIR.match(texto or "")
    if not m:
        return None
    return m.group(1).strip()       # también '¿Y quién inventó el foco?'


_SU = re.compile(r"\bsus?\s+([a-záéíóúüñ]+(?:\s+[a-záéíóúüñ]+)?)\s*[?!.]*\s*$", re.IGNORECASE)



def tema(texto):
    """'¿Qué es Python?' -> 'Python'."""
    pedido = _quiere_saber(texto)
    if pedido:
        return re.sub(r"(?i)^(?:el|la|los|las)\s+", "", pedido)
    t = re.sub(r"(?<=\w)[.,;:](?=\w)", " ", (texto or "").strip())
    t2 = _RELLENO.sub("", t, count=1)
    t = t2 if t2.strip() else t
    return t.strip(" ¿?¡!.,;:\"'").strip()


def _json(url):
    pedido = urllib.request.Request(url, headers={"User-Agent": AGENTE})
    with urllib.request.urlopen(pedido, timeout=TIEMPO) as r:
        return json.loads(r.read().decode("utf-8"))


def _recortar(texto, maximo=MAX_RESPUESTA):
    """Las primeras ORACIONES oraciones, sin pasarse de 'maximo' letras."""
    texto = " ".join((texto or "").split())
    oraciones = re.split(r"(?<=[.!?])\s+(?=[¿¡A-ZÁÉÍÓÚÑ0-9])", texto)
    corto = ""
    for o in oraciones[:ORACIONES]:
        if corto and len(corto) + 1 + len(o) > maximo:
            break
        corto = f"{corto} {o}".strip()
    if len(corto) <= maximo:
        return corto
    corte = corto.rfind(". ", 0, maximo)
    return corto[:corte + 1] if corte > 80 else corto[:maximo].rstrip() + "…"


def _se_parece(que, titulo):
    """¿El título del artículo se parece a lo que pidió la persona?"""
    a, b = llave(que), llave(re.sub(r"\s*\(.*?\)", "", titulo))
    if not a or not b:
        return False
    return a in b or b in a or difflib.SequenceMatcher(None, a, b).ratio() >= 0.75


def wikipedia(que):
    """Resumen del artículo de la Wikipedia en español que mejor coincide."""
    def buscar(texto):
        q = urllib.parse.urlencode({"action": "query", "list": "search",
                                    "srsearch": texto, "srlimit": 4,
                                    "srinfo": "suggestion", "format": "json"})
        return _json("https://es.wikipedia.org/w/api.php?" + q).get("query", {})

    consulta = buscar(que)
    hallados = consulta.get("search", [])
    # ¿Error de dedo? "Iroman" -> la Wikipedia sugiere "ironman": se busca
    # eso si ningún título se parece a lo que escribió.
    sugerencia = consulta.get("searchinfo", {}).get("suggestion")
    if sugerencia and not any(_se_parece(que, h["title"]) for h in hallados):
        hallados = buscar(sugerencia).get("search", []) or hallados
    # Primero los títulos que se parecen a lo que pidió ("Iron Man" antes que
    # un triatleta que solo menciona Ironman en su artículo).
    hallados.sort(key=lambda h: not _se_parece(que, h["title"]))
    # La primera puede ser de desambiguación ("Newton puede referirse a…"):
    # se prueba con las siguientes.
    for h in hallados:
        titulo = h["title"]
        resumen = _json("https://es.wikipedia.org/api/rest_v1/page/summary/"
                        + urllib.parse.quote(titulo.replace(" ", "_")))
        texto = (resumen.get("extract") or "").strip()
        if len(texto) >= 40 and resumen.get("type") != "disambiguation" \
                and "puede referirse a" not in texto[:200]:
            break
    else:
        return None
    fuente = (resumen.get("content_urls", {}).get("desktop", {}).get("page")
              or "https://es.wikipedia.org/wiki/"
              + urllib.parse.quote(titulo.replace(" ", "_")))
    return {"respuesta": _recortar(texto), "fuente": fuente,
            "texto": f"{titulo}\n{texto}"}


_ES = set("el la los las de del que en y es un una por con para se su al "
          "como más fue son".split())
_EN = set("the and of to is in for on with that was are by as from its".split())


def en_espanol(texto):
    """¿El texto está en español? (cuenta palabras comunes de cada idioma)."""
    palabras = re.findall(r"[a-záéíóúñ]+", (texto or "").lower())
    es = sum(w in _ES for w in palabras)
    en = sum(w in _EN for w in palabras)
    return es >= en


def duckduckgo(que):
    """Primeros resultados de DuckDuckGo (librería ddgs, sin clave)."""
    try:
        from ddgs import DDGS
    except ImportError:
        print("⚠️ Falta la librería ddgs:  pip install ddgs")
        return None
    resultados = list(DDGS(timeout=TIEMPO).text(que, region="mx-es",
                                                max_results=6) or [])
    resultados = [r for r in resultados if (r.get("body") or "").strip()
                  and en_espanol(r["body"])]
    if not resultados:
        return None
    primero = resultados[0]
    texto = "\n".join(f"{r.get('title', '')}\n{r['body'].strip()}"
                      for r in resultados)
    return {"respuesta": _recortar(primero["body"]),
            "fuente": primero.get("href", ""), "texto": texto}


def llave(texto):
    """'¿Qué es el Python?' y 'que es python' -> 'python' (la misma llave)."""
    t = unicodedata.normalize("NFD", tema(texto).lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    t = re.sub(r"[^a-z0-9ñ ]+", " ", t)
    palabras = [w for w in t.split()
                if w not in {"el", "la", "los", "las", "un", "una", "de", "del"}]
    return " ".join(palabras)


class Libreta:
    """Lo que Jarvis ya investigó, para contestar al instante (a cualquier
    persona) sin volver a buscar en internet. Se guarda en libreta.json."""

    DIAS = 30   # después de esto lo vuelve a investigar (por si cambió)

    def __init__(self, ruta):
        self.ruta = ruta
        self.candado = threading.Lock()
        try:
            with open(ruta, encoding="utf-8") as f:
                self.temas = json.load(f)
        except (OSError, ValueError):
            self.temas = {}

    def __len__(self):
        return len(self.temas)

    def buscar(self, texto):
        apunte = self.temas.get(llave(texto))
        if not apunte or time.time() - apunte.get("fecha", 0) > self.DIAS * 86400:
            return None
        return dict(apunte, buscador="libreta")

    def anotar(self, texto, hallado):
        k = llave(texto)
        if not k:
            return
        with self.candado:
            self.temas[k] = {"respuesta": hallado["respuesta"],
                             "fuente": hallado["fuente"],
                             "fecha": time.time()}
        self.guardar()

    def olvidar(self, texto):
        """Borra un apunte equivocado (le dijeron "no" a lo que encontró)."""
        with self.candado:
            quitado = self.temas.pop(llave(texto), None)
        if quitado:
            self.guardar()

    def guardar(self):
        with self.candado:
            os.makedirs(os.path.dirname(self.ruta) or ".", exist_ok=True)
            temporal = self.ruta + ".tmp"
            with open(temporal, "w", encoding="utf-8") as f:
                json.dump(self.temas, f, ensure_ascii=False)
            os.replace(temporal, self.ruta)


def investigar(pregunta):
    """Busca la respuesta: primero Wikipedia, luego DuckDuckGo. None si nada."""
    que = tema(pregunta)
    if len(que) < 2:
        return None
    for buscador in (wikipedia, duckduckgo):
        try:
            hallado = buscador(que)
        except Exception as e:      # sin internet, bloqueado, etc.
            print(f"⚠️ {buscador.__name__} falló buscando {que!r}: {e}")
            hallado = None
        if hallado:
            hallado["buscador"] = buscador.__name__
            hallado["tema"] = que
            return hallado
    return None


if __name__ == "__main__":
    import sys
    pregunta = " ".join(sys.argv[1:]) or "¿Qué es Python?"
    print(json.dumps(investigar(pregunta), ensure_ascii=False, indent=2))
