"""Mileen 1.0: un GPT completo, hecho desde cero.

Junta todo:
  embeddings (0.7) + posición
  -> varios bloques Transformer, cada uno con:
       atención de varias cabezas (0.9)  +  MLP (red de la 0.5)
       con LayerNorm y "atajos" (residuales) para que aprenda estable
  -> calificación para cada token (softmax, 0.4)
Las derivadas las calcula tensor.py solo (autograd).
"""
import json
import math

import numpy as np

from tensor import (EN_GPU, MEDIA, TIPO, Tensor, a_cpu, atencion_causal, capa_norma,
                    embedding, entropia_cruzada, lineal, parametro, xp)


def _normal(azar, *forma, escala=0.02):
    return xp.asarray(azar.normal(0, escala, forma), dtype=TIPO)


class Lineal:
    def __init__(self, entrada, salida, azar, escala=0.02):
        self.w = parametro(_normal(azar, entrada, salida, escala=escala))
        self.b = parametro(xp.zeros(salida, dtype=TIPO))

    def __call__(self, x):
        return lineal(x, self.w, self.b)   # Mileen 1.8: una sola operación

    def parametros(self):
        return [self.w, self.b]


class Norma:
    def __init__(self, d):
        self.gamma = parametro(xp.ones(d, dtype=TIPO))
        self.beta = parametro(xp.zeros(d, dtype=TIPO))

    def __call__(self, x):
        return capa_norma(x, self.gamma, self.beta)

    def parametros(self):
        return [self.gamma, self.beta]


class Atencion:
    """Varias cabezas de atención: cada una puede fijarse en algo distinto
    (una en quién habla, otra en la pregunta, otra en la palabra anterior)."""

    def __init__(self, d, cabezas, contexto, azar, escala_salida):
        assert d % cabezas == 0, "d debe dividirse entre las cabezas"
        self.d, self.h = d, cabezas
        self.q = Lineal(d, d, azar)
        self.k = Lineal(d, d, azar)
        self.v = Lineal(d, d, azar)
        self.salida = Lineal(d, d, azar, escala=escala_salida)
        # No se vale ver el futuro: -infinito arriba de la diagonal.
        mascara = np.triu(np.full((contexto, contexto), -1e9), k=1)
        self.mascara = xp.asarray(mascara, dtype=TIPO)
        self.ultima = None  # para ver a qué le puso atención
        self.mirar = False  # True para guardar `ultima` (gasta memoria)

    def __call__(self, x, cache=None):
        b, t, d = x.forma
        hd = d // self.h

        def cabezas(z):
            return z.reformar(b, t, self.h, hd).trasponer(0, 2, 1, 3)

        q, k, v = cabezas(self.q(x)), cabezas(self.k(x)), cabezas(self.v(x))
        if cache:
            # Solo consultamos el último token. Todas las claves que recibe
            # están en su pasado o en su propia posición. El recorte 1×1
            # de la máscara causal es cero y se aplica a todas las claves.
            k = Tensor(xp.concatenate((cache[0], k.datos), axis=-2))
            v = Tensor(xp.concatenate((cache[1], v.datos), axis=-2))
        if cache is not None:
            cache[:] = [k.datos, v.datos]
        # Mileen 1.8: puntajes -> escala -> máscara -> softmax -> mezclar,
        # todo en una operación que gasta mucha menos memoria (tensor.py).
        atendido = atencion_causal(q, k, v, self.mascara)
        self.ultima = atendido.probabilidades if self.mirar else None
        mezcla = atendido.trasponer(0, 2, 1, 3).reformar(b, t, d)
        return self.salida(mezcla)

    def parametros(self):
        return (self.q.parametros() + self.k.parametros()
                + self.v.parametros() + self.salida.parametros())


class Bloque:
    def __init__(self, d, cabezas, contexto, azar, escala_salida):
        self.n1, self.n2 = Norma(d), Norma(d)
        self.atencion = Atencion(d, cabezas, contexto, azar, escala_salida)
        self.mlp1 = Lineal(d, 4 * d, azar)
        self.mlp2 = Lineal(4 * d, d, azar, escala=escala_salida)

    def __call__(self, x, cache=None):
        x = x + self.atencion(self.n1(x), cache)           # mirar el contexto
        return x + self.mlp2(self.mlp1(self.n2(x)).gelu())  # pensar

    def parametros(self):
        return (self.n1.parametros() + self.n2.parametros()
                + self.atencion.parametros() + self.mlp1.parametros()
                + self.mlp2.parametros())


class GPT:
    def __init__(self, vocabulario, contexto=128, d=256, capas=4, cabezas=4,
                 semilla=0):
        self.config = dict(vocabulario=vocabulario, contexto=contexto, d=d,
                           capas=capas, cabezas=cabezas, semilla=semilla)
        azar = np.random.default_rng(semilla)
        escala_salida = 0.02 / math.sqrt(2 * capas)
        self.tokens = parametro(_normal(azar, vocabulario, d))
        self.posiciones = parametro(_normal(azar, contexto, d))
        self.bloques = [Bloque(d, cabezas, contexto, azar, escala_salida)
                        for _ in range(capas)]
        self.norma = Norma(d)
        self.cabeza = Lineal(d, vocabulario, azar)

    def parametros(self):
        p = [self.tokens, self.posiciones]
        for b in self.bloques:
            p += b.parametros()
        return p + self.norma.parametros() + self.cabeza.parametros()

    def cuantos_parametros(self):
        return sum(int(p.datos.size) for p in self.parametros())

    def __call__(self, ids):
        """ids: arreglo (lote, largo) de tokens -> calificaciones."""
        ids = xp.asarray(ids)
        _, t = ids.shape
        x = embedding(self.tokens, ids) + embedding(self.posiciones,
                                                    xp.arange(t))
        for bloque in self.bloques:
            x = bloque(x)
        return self.cabeza(self.norma(x))

    def perdida(self, ids, objetivos, pesos=None):
        calif = self(ids)
        b, t, v = calif.forma
        return entropia_cruzada(calif.reformar(b * t, v), objetivos, pesos)

    # ------------------------------------------------------- escribir
    def _generar_con_cache(self, ids, cache, posicion):
        ids = xp.asarray([ids])
        posiciones = xp.arange(posicion, posicion + ids.shape[1])
        x = embedding(self.tokens, ids) + embedding(self.posiciones, posiciones)
        for bloque, memoria in zip(self.bloques, cache):
            x = bloque(x, memoria)
        return self.cabeza(self.norma(x)).datos[0, -1]

    def generar(self, inicio, cuantos=100, temperatura=0.8, top_k=40,
                parar_en=None, azar=None, castigo=1.0, sin_repetir=0):
        """castigo > 1: le cuesta más repetir palabras que ya dijo.
        sin_repetir = n: nunca repite el mismo pedazo de n tokens seguidos
        (corta los ciclos tipo "el río Támesis y el río Támesis...")."""
        azar = azar or np.random.default_rng()
        tokens = list(inicio)
        n_inicio = len(tokens)
        contexto = self.config["contexto"]
        cache = None
        # Qué tan seguro estaba de cada pieza que eligió: al final queda en
        # self.confianza (0 a 1; ~1 = muy seguro, cerca de 0 = adivinando).
        seguridad = []
        # En fp16, _mm cambia su escala según el máximo de la entrada
        # completa. Las proyecciones previas pueden cambiar al añadir un token.
        # Si se pidió inspeccionar atención, conservamos la matriz completa.
        if (0 < len(tokens) < contexto and not MEDIA
                and not any(b.atencion.mirar for b in self.bloques)):
            cache = [[] for _ in self.bloques]
        for paso in range(cuantos):
            if cache is not None and len(tokens) <= contexto:
                ids = tokens if paso == 0 else tokens[-1:]
                logits = self._generar_con_cache(ids, cache, len(tokens) - len(ids))
                calif = a_cpu(logits) / temperatura
            else:
                # Al retirar el primer token, todos cambian de posición y
                # también pierden una parte de su historial de atención.
                cache = None
                ventana = np.array([tokens[-contexto:]])
                calif = a_cpu(self(ventana).datos)[0, -1] / temperatura
            dichos = tokens[n_inicio:]
            if castigo != 1.0 and dichos:
                usados = np.unique(np.array(dichos))
                c = calif[usados]
                calif[usados] = np.where(c > 0, c / castigo, c * castigo)
            if sin_repetir > 1 and len(dichos) >= sin_repetir - 1:
                cola = tuple(dichos[-(sin_repetir - 1):])
                for i in range(len(dichos) - sin_repetir + 1):
                    if tuple(dichos[i:i + sin_repetir - 1]) == cola:
                        calif[dichos[i + sin_repetir - 1]] = -np.inf
            if top_k:
                corte = np.sort(calif)[-min(top_k, len(calif))]
                calif = np.where(calif < corte, -np.inf, calif)
            if not np.isfinite(calif.max()):
                break
            p = np.exp(calif - calif.max())
            p /= p.sum()
            siguiente = int(azar.choice(len(p), p=p))
            seguridad.append(float(np.log(max(p[siguiente], 1e-12))))
            tokens.append(siguiente)
            if parar_en is not None and siguiente in parar_en:
                break
        self.confianza = float(np.exp(np.mean(seguridad))) if seguridad else None
        return tokens

    # ---------------------------------------------- guardar y cargar
    def guardar(self, ruta):
        np.savez(ruta, config=json.dumps(self.config),
                 **{f"p{i}": a_cpu(p.datos)
                    for i, p in enumerate(self.parametros())})

    @classmethod
    def cargar(cls, ruta):
        datos = np.load(ruta)
        modelo = cls(**json.loads(str(datos["config"])))
        for i, p in enumerate(modelo.parametros()):
            p.datos = xp.asarray(datos[f"p{i}"], dtype=TIPO)
        return modelo


class AdamW:
    """El optimizador que usan los modelos grandes: como 'peso -= tasa ×
    derivada' (lección 3), pero con memoria del camino y pasos adaptables."""

    def __init__(self, parametros, tasa=3e-4, betas=(0.9, 0.95),
                 decaimiento=0.1, recorte=1.0):
        self.p = parametros
        self.tasa, self.b1, self.b2 = tasa, *betas
        self.decaimiento, self.recorte = decaimiento, recorte
        self.m = [xp.zeros_like(p.datos) for p in parametros]
        self.v = [xp.zeros_like(p.datos) for p in parametros]
        self.paso_n = 0

    def limpiar(self):
        for p in self.p:
            p.grad = None

    def paso(self):
        self.paso_n += 1
        # Si las derivadas son enormes, se recortan para no "brincar el valle".
        # La suma se hace TODA en la GPU y se pide una sola vez (antes se
        # pedía una vez por cada parámetro y la GPU se quedaba esperando).
        con_grad = [p for p in self.p if p.grad is not None]
        norma = float(xp.sqrt(sum((p.grad * p.grad).sum() for p in con_grad)))
        factor = min(1.0, self.recorte / (norma + 1e-6))
        c1 = 1 - self.b1 ** self.paso_n
        c2 = 1 - self.b2 ** self.paso_n
        for p, m, v in zip(self.p, self.m, self.v):
            if p.grad is None:
                continue
            g = p.grad * factor
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            if p.datos.ndim >= 2:  # el decaimiento solo a matrices
                p.datos -= self.tasa * self.decaimiento * p.datos
            p.datos -= self.tasa * (m / c1) / (xp.sqrt(v / c2) + 1e-8)
        return norma

    # ------------------------------------------- memoria del optimizador
    def guardar(self, ruta):
        """Guarda la 'memoria del camino' (m y v). Sin esto, cada vez que
        vuelves a correr Colab el optimizador empieza ciego y el error brinca."""
        np.savez(ruta, paso_n=self.paso_n,
                 **{f"m{i}": a_cpu(m) for i, m in enumerate(self.m)},
                 **{f"v{i}": a_cpu(v) for i, v in enumerate(self.v)})

    def cargar(self, ruta):
        """Regresa True si la memoria guardada le queda a este modelo."""
        datos = np.load(ruta)
        if any(f"m{i}" not in datos or datos[f"m{i}"].shape != m.shape
               for i, m in enumerate(self.m)):
            return False   # el modelo creció o cambió: memoria nueva
        self.m = [xp.asarray(datos[f"m{i}"], dtype=TIPO)
                  for i in range(len(self.m))]
        self.v = [xp.asarray(datos[f"v{i}"], dtype=TIPO)
                  for i in range(len(self.v))]
        self.paso_n = int(datos["paso_n"])
        return True


def tasa_coseno(paso, maxima, minima, meta, calentar=0, inicio=0):
    """Tasa de aprendizaje que baja suave como media ola (coseno):
    empieza en `maxima` y llega a `minima` en el paso `meta`.
    `calentar`: los primeros pasos después de `inicio` sube poco a poco,
    para no dar un brinco si el optimizador empieza sin memoria."""
    avance = min(paso / max(meta, 1), 1.0)
    tasa = minima + 0.5 * (maxima - minima) * (1 + math.cos(math.pi * avance))
    if calentar and paso - inicio < calentar:
        tasa *= (paso - inicio + 1) / calentar
    return tasa


def evaluar(modelo, tokens, lotes=20, lote=32, semilla=123):
    """Error en texto que el modelo NUNCA usó para aprender (error de prueba).
    Siempre los mismos pedazos, para comparar ronda contra ronda."""
    tokens = np.asarray(tokens)
    t = modelo.config["contexto"]
    azar = np.random.default_rng(semilla)
    total = 0.0
    for _ in range(lotes):
        inicios = azar.integers(0, len(tokens) - t - 1, size=lote)
        x = np.stack([tokens[i:i + t] for i in inicios])
        y = np.stack([tokens[i + 1:i + t + 1] for i in inicios])
        total += float(a_cpu(modelo.perdida(x, y).datos))
    return total / lotes


def entrenar(modelo, tokens, pasos=1000, lote=16, tasa=3e-4, avisar_cada=100,
             avisar=print, semilla=0, optim=None, tasa_fn=None, paso_inicial=0,
             acumular=1, pesos=None):
    """Entrena con pedazos al azar del texto. Regresa el historial de error.
    Pasa el mismo `optim` en varias llamadas para que no pierda su memoria.
    `tasa_fn(paso_global)`: si la pasas, la tasa cambia en cada paso.
    `acumular` (Mileen 1.6): junta las derivadas de varios lotes antes de dar
    un paso. lote=8, acumular=8 aprende como un lote de 64, pero solo ocupa
    la memoria de 8. Así cabe un Jarvis grande en la GPU."""
    tokens = np.asarray(tokens)
    if pesos is not None:   # Mileen 2.3: un peso por token (0 = no cuenta)
        pesos = np.asarray(pesos, dtype=np.float32)
    t = modelo.config["contexto"]
    if len(tokens) <= t + 1:
        raise ValueError("Hace falta más texto que el tamaño del contexto.")
    azar = np.random.default_rng(semilla)
    optim = optim or AdamW(modelo.parametros(), tasa=tasa)
    historial = []
    acumular = max(int(acumular), 1)
    for paso in range(1, pasos + 1):
        if tasa_fn is not None:
            optim.tasa = tasa_fn(paso_inicial + paso)
        optim.limpiar()
        suma = 0.0
        for _ in range(acumular):
            inicios = azar.integers(0, len(tokens) - t - 1, size=lote)
            x = np.stack([tokens[i:i + t] for i in inicios])
            y = np.stack([tokens[i + 1:i + t + 1] for i in inicios])
            w = (None if pesos is None else
                 np.stack([pesos[i + 1:i + t + 1] for i in inicios]))
            perdida = modelo.perdida(x, y, w)
            # Cada pedazo cuenta 1/acumular: al final las derivadas suman
            # el promedio, igual que si fuera un solo lote grande.
            (perdida * (1.0 / acumular)).backward()
            suma = suma + perdida.datos   # se queda en la GPU, sin esperar
        optim.paso()
        historial.append(float(a_cpu(suma)) / acumular)
        if avisar and (paso % avisar_cada == 0 or paso == 1):
            reciente = historial[-avisar_cada:]
            avisar(f"paso {paso}/{pasos} · error {sum(reciente) / len(reciente):.3f}"
                   f"{' · GPU' if EN_GPU else ''}")
    return historial