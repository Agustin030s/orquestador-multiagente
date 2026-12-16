"""Exporta el grafo: docs/graph.mmd (texto Mermaid) y docs/graph.png.

- draw_mermaid() genera el texto SIN red (es lo que se pega en el README).
- draw_mermaid_png() usa por defecto el servicio externo mermaid.ink: si no
  hay red, se avisa y se conserva el .mmd.
No necesita API keys: el grafo se arma con LLMs vacíos (nunca se ejecuta).

Uso: python scripts/export_graph.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import DOCS_DIR  # noqa: E402
from graph import build_graph  # noqa: E402
from llm import LLMs  # noqa: E402


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    grafo = build_graph(llms=LLMs.vacios()).get_graph()

    mermaid = grafo.draw_mermaid()
    (DOCS_DIR / "graph.mmd").write_text(mermaid, encoding="utf-8", newline="\n")
    print(f"Mermaid guardado en docs/graph.mmd:\n\n{mermaid}")

    try:
        (DOCS_DIR / "graph.png").write_bytes(grafo.draw_mermaid_png())
        print("PNG guardado en docs/graph.png (renderizado con mermaid.ink).")
    except Exception as exc:  # noqa: BLE001 - sin red el PNG es opcional
        print(f"AVISO: no se pudo generar el PNG ({type(exc).__name__}). El .mmd sí se guardó.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
