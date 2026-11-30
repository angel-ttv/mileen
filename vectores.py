
def sumar(a, b):
    if len(a) != len(b):
        raise ValueError("Los vectores deben tener el mismo tamaño")

    return [x + y for x, y in zip(a, b)]


def por_numero(n, v):
    return [n * x for x in v]


def producto_punto(a, b):
    if len(a) != len(b):
        raise ValueError("Los vectores deben tener el mismo tamaño")

    return sum(x * y for x, y in zip(a, b))


