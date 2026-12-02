"""Mileen 1.0: Tensor con derivadas automáticas (autograd).

Hasta la 0.9 escribimos cada derivada a mano. Aquí cada operación guarda
cómo se calcula su derivada, y `backward()` las recorre al revés solita:
así funcionan PyTorch y todas las librerías serias.

NumPy (o CuPy en la GPU) solo hace las cuentas rápido: es una calculadora.
Nada de aquí viene pre-entrenado.
"""
import os

import numpy as np


def _elegir_calculadora():
    """CuPy si hay GPU (Colab), si no NumPy. MILEEN_GPU=0 fuerza NumPy."""
    if os.getenv("MILEEN_GPU", "1") != "0":
        # TF32: en GPUs nuevas (L4, A100) multiplica matrices ~2-3 veces más
        # rápido casi sin perder precisión. En la T4 no hace nada.
        os.environ.setdefault("CUPY_TF32", "1")
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() > 0:
                return cp, True
        except Exception:  # noqa: BLE001 - sin GPU, sin problema
            pass
    return np, False


xp, EN_GPU = _elegir_calculadora()
TIPO = xp.float32


def a_cpu(arreglo):
    """Regresa un arreglo de NumPy aunque venga de la GPU."""
    return arreglo.get() if EN_GPU else arreglo


def _ajustar(g, forma):
    """Deshace el 'broadcasting': suma la derivada en las dimensiones que se
    repitieron, para que tenga la forma del tensor original."""
    while g.ndim > len(forma):
        g = g.sum(axis=0)
    for i, n in enumerate(forma):
        if n == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    def __init__(self, datos, hijos=(), requiere_grad=False):
        if isinstance(datos, Tensor):
            datos = datos.datos
        self.datos = xp.asarray(datos, dtype=TIPO)
        self.grad = None
        self._hijos = hijos
        self._atras = None
        self.requiere_grad = requiere_grad or any(h.requiere_grad
                                                  for h in hijos)

    @property
    def forma(self):
        return self.datos.shape

    def __repr__(self):
        return f"Tensor(forma={self.forma})"

    def _sumar_grad(self, g):
        if self.requiere_grad:
            self.grad = g if self.grad is None else self.grad + g

    # ----------------------------------------------------- operaciones
    def __add__(self, otro):
        otro = otro if isinstance(otro, Tensor) else Tensor(otro)
        sal = Tensor(self.datos + otro.datos, (self, otro))

        def atras(g):
            self._sumar_grad(_ajustar(g, self.forma))
            otro._sumar_grad(_ajustar(g, otro.forma))
        sal._atras = atras
        return sal

    __radd__ = __add__

    def __neg__(self):
        return self * -1.0

    def __sub__(self, otro):
        return self + (-otro if isinstance(otro, Tensor) else Tensor(-otro))

    def __mul__(self, otro):
        otro = otro if isinstance(otro, Tensor) else Tensor(otro)
        sal = Tensor(self.datos * otro.datos, (self, otro))

        def atras(g):
            self._sumar_grad(_ajustar(g * otro.datos, self.forma))
            otro._sumar_grad(_ajustar(g * self.datos, otro.forma))
        sal._atras = atras
        return sal

    __rmul__ = __mul__

    def __matmul__(self, otro):
        """Multiplicación de matrices (lección 2), en lotes."""
        sal = Tensor(self.datos @ otro.datos, (self, otro))

        def atras(g):
            self._sumar_grad(_ajustar(g @ xp.swapaxes(otro.datos, -1, -2),
                                      self.forma))
            otro._sumar_grad(_ajustar(xp.swapaxes(self.datos, -1, -2) @ g,
                                      otro.forma))
        sal._atras = atras
        return sal

    def suma(self, eje=None, mantener=False):
        sal = Tensor(self.datos.sum(axis=eje, keepdims=mantener), (self,))

        def atras(g):
            if eje is not None and not mantener:
                g = xp.expand_dims(g, eje)
            self._sumar_grad(xp.broadcast_to(g, self.forma).astype(TIPO))
        sal._atras = atras
        return sal

    def promedio(self):
        return self.suma() * (1.0 / self.datos.size)

    def reformar(self, *forma):
        original = self.forma
        sal = Tensor(self.datos.reshape(forma), (self,))
        sal._atras = lambda g: self._sumar_grad(g.reshape(original))
        return sal

    def trasponer(self, *ejes):
        inverso = tuple(int(i) for i in np.argsort(ejes))
        sal = Tensor(self.datos.transpose(ejes), (self,))
        sal._atras = lambda g: self._sumar_grad(g.transpose(inverso))
        return sal

    # ------------------------------------- funciones de activación, etc.
    def softmax(self):
        """Probabilidades en el último eje (lección 4)."""
        e = xp.exp(self.datos - self.datos.max(axis=-1, keepdims=True))
        s = e / e.sum(axis=-1, keepdims=True)
        sal = Tensor(s, (self,))

        def atras(g):
            self._sumar_grad(s * (g - (g * s).sum(axis=-1, keepdims=True)))
        sal._atras = atras
        return sal

    def gelu(self):
        """Activación de los Transformers modernos (como tanh, pero suave)."""
        x = self.datos
        k = TIPO(0.7978845608)  # raíz de 2/pi
        interno = k * (x + 0.044715 * x ** 3)
        t = xp.tanh(interno)
        sal = Tensor(0.5 * x * (1 + t), (self,))

        def atras(g):
            derivada = (0.5 * (1 + t) + 0.5 * x * (1 - t * t)
                        * k * (1 + 3 * 0.044715 * x * x))
            self._sumar_grad(g * derivada)
        sal._atras = atras
        return sal

    # --------------------------------------------- aprender (lección 3)
    def backward(self):
        """Recorre la cuenta al revés y calcula todas las derivadas."""
        orden, vistos, pila = [], set(), [(self, False)]
        while pila:
            nodo, listo = pila.pop()
            if listo:
                orden.append(nodo)
                continue
            if id(nodo) in vistos:
                continue
            vistos.add(id(nodo))
            pila.append((nodo, True))
            for hijo in nodo._hijos:
                if id(hijo) not in vistos:
                    pila.append((hijo, False))
        self.grad = xp.ones_like(self.datos)
        for nodo in reversed(orden):
            if nodo._atras is not None and nodo.grad is not None:
                nodo._atras(nodo.grad)


def parametro(datos):
    return Tensor(datos, requiere_grad=True)


def embedding(tabla, ids):
    """Busca el vector de cada token (lección 0.7)."""
    ids = xp.asarray(ids)
    sal = Tensor(tabla.datos[ids], (tabla,))

    def atras(g):
        gt = xp.zeros_like(tabla.datos)
        if EN_GPU:
            import cupyx
            cupyx.scatter_add(gt, ids.reshape(-1),
                              g.reshape(-1, gt.shape[-1]))
        else:
            np.add.at(gt, ids.reshape(-1), g.reshape(-1, gt.shape[-1]))
        tabla._sumar_grad(gt)
    sal._atras = atras
    return sal


def capa_norma(x, gamma, beta, eps=1e-5):
    """LayerNorm: acomoda cada vector para que tenga promedio 0 y escala 1.
    Ayuda a que las redes de muchas capas aprendan estables."""
    d = x.datos
    mu = d.mean(axis=-1, keepdims=True)
    var = d.var(axis=-1, keepdims=True)
    inv = 1.0 / xp.sqrt(var + eps)
    xn = (d - mu) * inv
    sal = Tensor(xn * gamma.datos + beta.datos, (x, gamma, beta))

    def atras(g):
        n = d.shape[-1]
        gxn = g * gamma.datos
        gx = inv / n * (n * gxn - gxn.sum(axis=-1, keepdims=True)
                        - xn * (gxn * xn).sum(axis=-1, keepdims=True))
        x._sumar_grad(gx)
        gamma._sumar_grad(_ajustar(g * xn, gamma.forma))
        beta._sumar_grad(_ajustar(g, beta.forma))
    sal._atras = atras
    return sal


def entropia_cruzada(calificaciones, objetivos):
    """El error de un modelo de lenguaje: qué tan poca probabilidad le dio
    al token correcto (promedio). Es el 'loss' de las lecciones."""
    c = calificaciones.datos
    objetivos = xp.asarray(objetivos).reshape(-1)
    n = c.shape[0]
    m = c.max(axis=-1, keepdims=True)
    log_suma = xp.log(xp.exp(c - m).sum(axis=-1, keepdims=True)) + m
    log_p = c - log_suma
    filas = xp.arange(n)
    perdida = -log_p[filas, objetivos].mean()
    sal = Tensor(perdida, (calificaciones,))

    def atras(g):
        p = xp.exp(log_p)
        p[filas, objetivos] -= 1
        calificaciones._sumar_grad(g * p / n)
    sal._atras = atras
    return sal