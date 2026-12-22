"""Confusion matrix drawn as page cells, so it can animate when the run changes."""
from html import escape

from matplotlib.colors import LinearSegmentedColormap, to_hex
import numpy as np

from src.labels import CLASSES

STEP_MS = 45  # delay between one diagonal line of cells and the next


def matrix_html(cm: np.ndarray, title: str, colors: dict, decimals: bool = False) -> str:
    """Return the matrix as HTML. Cells appear from the top left to the bottom right."""
    cm = np.asarray(cm)
    top = float(cm.max()) or 1.0
    color_map = LinearSegmentedColormap.from_list("navcorp_confusion", colors["confusion"])
    cells = ['<div class="cm-label"></div>']
    cells += [f'<div class="cm-label">{name}</div>' for name in CLASSES]
    for row, true_name in enumerate(CLASSES):
        cells.append(f'<div class="cm-label">{true_name}</div>')
        for column, predicted_name in enumerate(CLASSES):
            value = cm[row, column]
            share = float(value) / top
            text = f"{value:.2f}" if decimals else f"{int(value):,}"
            ink = colors["annotation_high"] if share > 0.5 else colors["annotation_low"]
            kind = "cm-cell cm-right" if row == column else "cm-cell"
            cells.append(
                f'<div class="{kind}" title="True {true_name}, predicted {predicted_name}: {text}" '
                f'style="background:{to_hex(color_map(share))};color:{ink};'
                f'animation-delay:{(row + column) * STEP_MS}ms">{text}</div>'
            )
    return (
        f'<div class="cm"><div class="cm-title">{escape(title)}</div>'
        f'<div class="cm-body"><div class="cm-side">True class</div>'
        f'<div class="cm-grid">{"".join(cells)}</div></div>'
        f'<div class="cm-foot">Predicted class</div></div>'
    )
