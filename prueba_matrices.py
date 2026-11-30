from matrices import matriz_por_vector

assert matriz_por_vector([[1, 2, 3], [4, 5, 6]], [1, 0, 2]) == [7, 16]
assert matriz_por_vector([[2, 1], [0, 4]], [3, 2]) == [8, 8]
assert matriz_por_vector([[8, 5, 1], [1, 9, 0], [2, 0, 9]], [1, 9, 2]) == [55, 82, 20]  # Mayamind
print("✅ Mileen 0.2 funciona")