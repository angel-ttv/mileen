from vectores import sumar, por_numero, producto_punto

assert sumar([1, 2], [3, 4]) == [4, 6]
assert sumar([2, 0], [1, 5]) == [3, 5]
assert por_numero(3, [1, 4, 2]) == [3, 12, 6]
assert producto_punto([1, 2, 3], [4, 5, 6]) == 32
assert producto_punto([8, 5, 3], [7, 5, 2]) == 87

try:
    producto_punto([1, 2, 3], [4, 5])
    print("❌ Debió marcar error")
except ValueError:
    print("✅ Detecta tamaños distintos")

print("✅ Mileen 0.1 funciona")