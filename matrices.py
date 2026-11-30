from vectores import producto_punto

def matriz_por_vector(M, v):
    resultado = []
    for fila in M:
        resultado.append(producto_punto(fila, v))
    return resultado