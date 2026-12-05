import numpy as np

from tensor import a_cpu, entropia_cruzada, parametro


datos = np.array([[10000., 10001., 9999.], [-10000., -10002., -9999.]])
ids = np.array([0, 2])
exp = np.exp(datos - datos.max(axis=1, keepdims=True))
probs = exp / exp.sum(axis=1, keepdims=True)

for pesos in (None, np.array([1., 0.]), np.zeros(2)):
    w = np.ones(2) if pesos is None else pesos
    total = max(w.sum(), 1.)
    logits = parametro(datos)
    perdida = entropia_cruzada(logits, ids, pesos)

    np.testing.assert_allclose(
        a_cpu(perdida.datos),
        -(np.log(probs[np.arange(2), ids]) * w).sum() / total,
        atol=1e-6,
    )

    perdida.backward()
    objetivo = np.eye(3)[ids]
    np.testing.assert_allclose(
        a_cpu(logits.grad),
        (probs - objetivo) * w[:, None] / total,
        atol=1e-6,
    )
