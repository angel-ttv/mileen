"""Mileen 0.6: tokenizador. Convierte texto en números y de regreso.

Funciona como los de los modelos grandes (BPE, "Byte Pair Encoding"):
  1. Empieza con letras sueltas.
  2. Busca las dos piezas que más seguido van juntas ("q" + "u").
  3. Las junta en una pieza nueva ("qu") y repite.
Así aprende solo sílabas y palabras comunes de TUS textos.
"""
import json
import re
from collections import Counter

DESCONOCIDO = "<?>"
# Separa en pedazos: palabras con su espacio de adelante, o espacios sueltos.
PEDAZOS = re.compile(r" ?[^\s]+|\s+")


class Tokenizador:
    def __init__(self):
        self.uniones = []          # en el orden en que las aprendió
        self.vocabulario = []      # id -> pieza
        self.ids = {}              # pieza -> id

    # ------------------------------------------------------------ aprender
    def entrenar(self, texto, tamano=300):
        """Aprende piezas hasta tener `tamano` tokens en total."""
        letras = sorted(set(texto))
        self.vocabulario = [DESCONOCIDO] + letras
        self.uniones = []
        # Cada pedazo de texto como lista de letras, y cuántas veces aparece.
        pedazos = Counter(PEDAZOS.findall(texto))
        partido = {p: list(p) for p in pedazos}

        while len(self.vocabulario) < tamano:
            parejas = Counter()
            for pedazo, veces in pedazos.items():
                piezas = partido[pedazo]
                for a, b in zip(piezas, piezas[1:]):
                    parejas[(a, b)] += veces
            if not parejas:
                break  # ya no hay nada que juntar
            (a, b), veces = parejas.most_common(1)[0]
            if veces < 2:
                break  # juntar algo que sale una vez no ayuda
            nueva = a + b
            self.uniones.append((a, b))
            self.vocabulario.append(nueva)
            for pedazo in pedazos:
                partido[pedazo] = self._unir(partido[pedazo], a, b)
        self.ids = {pieza: i for i, pieza in enumerate(self.vocabulario)}
        return self

    @staticmethod
    def _unir(piezas, a, b):
        salida, i = [], 0
        while i < len(piezas):
            if i < len(piezas) - 1 and piezas[i] == a and piezas[i + 1] == b:
                salida.append(a + b)
                i += 2
            else:
                salida.append(piezas[i])
                i += 1
        return salida

    # ------------------------------------------------------------- usar
    def piezas(self, texto):
        """Texto -> lista de piezas (para ver cómo lo corta)."""
        # Un libro repite mucho las mismas palabras: cada palabra se corta
        # una sola vez y se recuerda (así un libro entero tarda segundos).
        if getattr(self, "_memoria", None) is None:
            self._memoria = {}
        resultado = []
        for pedazo in PEDAZOS.findall(texto):
            partes = self._memoria.get(pedazo)
            if partes is None:
                partes = list(pedazo)
                for a, b in self.uniones:
                    if len(partes) == 1:
                        break
                    partes = self._unir(partes, a, b)
                self._memoria[pedazo] = partes
            resultado.extend(partes)
        return resultado

    def codificar(self, texto):
        """Texto -> lista de números (tokens)."""
        return [self.ids.get(p, 0) for p in self.piezas(texto)]

    def decodificar(self, tokens):
        """Lista de números -> texto."""
        return "".join(self.vocabulario[t] for t in tokens)

    # ------------------------------------------------------ guardar/cargar
    def guardar(self, ruta):
        with open(ruta, "w", encoding="utf-8") as f:
            json.dump({"vocabulario": self.vocabulario,
                       "uniones": self.uniones}, f, ensure_ascii=False)

    @classmethod
    def cargar(cls, ruta):
        with open(ruta, encoding="utf-8") as f:
            datos = json.load(f)
        t = cls()
        t.vocabulario = datos["vocabulario"]
        t.uniones = [tuple(u) for u in datos["uniones"]]
        t.ids = {pieza: i for i, pieza in enumerate(t.vocabulario)}
        return t