"""Mileen 0.9: atención. Jarvis puede mirar TODA la frase, no solo las
últimas 3 palabras.

Para cada token, la atención pregunta:
  "De todo lo que ya se escribió, ¿qué me importa para adivinar lo que sigue?"
  - consulta (q): lo que este token está buscando
  - clave    (k): lo que cada token anterior ofrece
  - valor    (v): la información que cada token anterior entrega
  Se compara q con cada k (producto punto, lección 1), se vuelve
  porcentajes (softmax, lección 4) y se mezclan los v con esos porcentajes.

Es una capa de Transformer (una cabeza, sin la parte MLP), la pieza del
paper "Attention Is All You Need" (2017).
"""
import math
import random

from probabilidad import softmax


def _matvec(M, v):
    return [sum(m * x for m, x in zip(fila, v)) for fila in M]


def _matriz(filas, columnas, escala, azar):
    return [[azar.uniform(-escala, escala) for _ in range(columnas)]
            for _ in range(filas)]


class Transformer:
    def __init__(self, tamano_vocab, largo=16, dimensiones=16, semilla=None):
        azar = random.Random(semilla)
        self.azar = azar
        self.v, self.t, self.d = tamano_vocab, largo, dimensiones
        e = 1 / math.sqrt(dimensiones)
        self.emb = _matriz(tamano_vocab, dimensiones, 0.1, azar)
        self.pos = _matriz(largo, dimensiones, 0.1, azar)   # dónde va cada token
        self.wq = _matriz(dimensiones, dimensiones, e, azar)
        self.wk = _matriz(dimensiones, dimensiones, e, azar)
        self.wv = _matriz(dimensiones, dimensiones, e, azar)
        self.wo = _matriz(dimensiones, dimensiones, e, azar)
        self.wsal = _matriz(tamano_vocab, dimensiones, e, azar)
        self.bsal = [0.0] * tamano_vocab

    def parametros(self):
        return {"emb": self.emb, "pos": self.pos, "wq": self.wq,
                "wk": self.wk, "wv": self.wv, "wo": self.wo,
                "wsal": self.wsal, "bsal": [self.bsal]}

    # --------------------------------------------------------- adelante
    def adelante(self, tokens):
        d = self.d
        x = [[a + b for a, b in zip(self.emb[t], self.pos[i])]
             for i, t in enumerate(tokens)]
        q = [_matvec(self.wq, xi) for xi in x]
        k = [_matvec(self.wk, xi) for xi in x]
        v = [_matvec(self.wv, xi) for xi in x]
        atencion, o = [], []
        for i in range(len(tokens)):
            # Solo puede mirar hacia atrás (j <= i): no se vale ver el futuro.
            puntajes = [sum(a * b for a, b in zip(q[i], k[j])) / math.sqrt(d)
                        for j in range(i + 1)]
            a = softmax(puntajes)
            atencion.append(a)
            o.append([sum(a[j] * v[j][c] for j in range(i + 1))
                      for c in range(d)])
        y = [[xi_c + oi_c for xi_c, oi_c in zip(xi, _matvec(self.wo, oi))]
             for xi, oi in zip(x, o)]
        calif = [[s + b for s, b in zip(_matvec(self.wsal, yi), self.bsal)]
                 for yi in y]
        return {"x": x, "q": q, "k": k, "v": v, "a": atencion, "o": o,
                "y": y, "calif": calif}

    def perdida(self, tokens, objetivos):
        c = self.adelante(tokens)["calif"]
        return sum(-math.log(max(softmax(ci)[t], 1e-12))
                   for ci, t in zip(c, objetivos)) / len(objetivos)

    # --------------------------------------------------- hacia atrás
    def gradientes(self, tokens, objetivos):
        """Retropropagación a mano por toda la atención (lección 3)."""
        d, n = self.d, len(tokens)
        c = self.adelante(tokens)
        g = {nombre: [[0.0] * len(fila) for fila in m]
             for nombre, m in self.parametros().items()}
        dx = [[0.0] * d for _ in range(n)]
        do = [[0.0] * d for _ in range(n)]
        perdida = 0.0
        for i in range(n):
            p = softmax(c["calif"][i])
            perdida -= math.log(max(p[objetivos[i]], 1e-12))
            dcal = [pk / n for pk in p]
            dcal[objetivos[i]] -= 1 / n
            dy = [0.0] * d
            for kk in range(self.v):
                if dcal[kk] == 0:
                    continue
                g["bsal"][0][kk] += dcal[kk]
                fila, gfila = self.wsal[kk], g["wsal"][kk]
                for cc in range(d):
                    gfila[cc] += dcal[kk] * c["y"][i][cc]
                    dy[cc] += fila[cc] * dcal[kk]
            # y = x + Wo·o
            for cc in range(d):
                dx[i][cc] += dy[cc]
            for r in range(d):
                for cc in range(d):
                    g["wo"][r][cc] += dy[r] * c["o"][i][cc]
                    do[i][cc] += self.wo[r][cc] * dy[r]
        dq = [[0.0] * d for _ in range(n)]
        dk = [[0.0] * d for _ in range(n)]
        dv = [[0.0] * d for _ in range(n)]
        raiz = math.sqrt(d)
        for i in range(n):
            a = c["a"][i]
            da = [sum(do[i][cc] * c["v"][j][cc] for cc in range(d))
                  for j in range(i + 1)]
            for j in range(i + 1):
                for cc in range(d):
                    dv[j][cc] += a[j] * do[i][cc]
            promedio = sum(a[j] * da[j] for j in range(i + 1))
            for j in range(i + 1):
                ds = a[j] * (da[j] - promedio) / raiz
                for cc in range(d):
                    dq[i][cc] += ds * c["k"][j][cc]
                    dk[j][cc] += ds * c["q"][i][cc]
        for nombre, dw in (("wq", dq), ("wk", dk), ("wv", dv)):
            W, gW = getattr(self, nombre), g[nombre]
            for i in range(n):
                for r in range(d):
                    if dw[i][r] == 0:
                        continue
                    for cc in range(d):
                        gW[r][cc] += dw[i][r] * c["x"][i][cc]
                        dx[i][cc] += W[r][cc] * dw[i][r]
        for i, t in enumerate(tokens):
            for cc in range(d):
                g["emb"][t][cc] += dx[i][cc]
                g["pos"][i][cc] += dx[i][cc]
        return perdida / n, g

    # -------------------------------------------------------- entrenar
    def entrenar(self, tokens, vueltas=60, tasa=0.1, paso=4, avisar=None):
        historial = []
        for vuelta in range(vueltas):
            # Cada vuelta empieza en un lugar distinto, para que vea cada
            # frase en todas las posiciones (y no se la aprenda de memoria).
            inicio = self.azar.randrange(paso)
            ventanas = [tokens[i:i + self.t + 1] for i in
                        range(inicio, max(inicio + 1, len(tokens) - self.t), paso)]
            self.azar.shuffle(ventanas)
            total = 0.0
            for ventana in ventanas:
                perdida, g = self.gradientes(ventana[:-1], ventana[1:])
                total += perdida
                for nombre, m in self.parametros().items():
                    for fila, gfila in zip(m, g[nombre]):
                        for cc in range(len(fila)):
                            fila[cc] -= tasa * gfila[cc]
            historial.append(total / len(ventanas))
            if avisar:
                avisar(vuelta + 1, historial[-1])
        return historial

    # ----------------------------------------------------------- usar
    def generar(self, inicio, cuantos=40, temperatura=0.6, parar_en=None):
        tokens = list(inicio)
        for _ in range(cuantos):
            ventana = tokens[-self.t:]
            calif = self.adelante(ventana)["calif"][-1]
            p = softmax(calif, temperatura)
            siguiente = self.azar.choices(range(self.v), weights=p, k=1)[0]
            tokens.append(siguiente)
            if parar_en is not None and siguiente in parar_en:
                break
        return tokens

    def a_que_pone_atencion(self, tokens):
        """Para el último token: cuánto mira a cada token anterior."""
        ventana = tokens[-self.t:]
        return self.adelante(ventana)["a"][-1]