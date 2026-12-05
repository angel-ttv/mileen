"""Comprueba la lectura de checkpoints y la exportación sin escritorio."""
from pathlib import Path
import tempfile

from monitorear_jarvis import graficar, leer_checkpoints


with tempfile.TemporaryDirectory() as carpeta:
    log = Path(carpeta) / "entrenar.log"
    log.write_text(
        "Updated property [core/project].\n"
        "--- 103,206 pasos en total · 800 s · 51,180 tokens/s · tasa 8.98e-05 · "
        "🧪 error de prueba 3.422 · 💾 guardado · así escribe Jarvis ahora:\n"
        "--- 103,706 pasos en total · 961 s · 51,167 tokens/s · tasa 8.86e-05 · "
        "🧪 error de prueba 3.419 · 💾 guardado · así escribe Jarvis ahora:\n"
        "--- 104,206 pasos en total · 51,100 tokens/s · error de prueba 3.4",
        encoding="utf-8",
    )
    puntos = leer_checkpoints(log)
    assert puntos == [(103206, (51180, 3.422)), (103706, (51167, 3.419))]
    salida = Path(carpeta) / "progreso.png"
    graficar(puntos, salida)
    assert salida.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert not salida.with_suffix(".tmp.png").exists()

print("Monitor de Jarvis: lectura y PNG correctos.")
