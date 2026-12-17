"""Style commun des figures : palette vérifiée pour le daltonisme, axes discrets."""

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE = "#257de0", "#f47230"
NEGATIVE, POSITIVE = "#ec4647", "#257de0"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "bleu", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
# Échelle ordonnée : plus la congestion est élevée, plus la teinte est foncée.
LEVEL_COLORS = {"Faible": "#84b9f3", "Modérée": "#257de0", "Élevée": "#0e3d7e"}
WEEKDAYS = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
MONTHS = ["Janv.", "Févr.", "Mars", "Avr.", "Mai", "Juin",
          "Juil.", "Août", "Sept.", "Oct.", "Nov.", "Déc."]


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
            "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
            "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
            "axes.titlepad": 12, "axes.edgecolor": GRID, "axes.axisbelow": True,
            "axes.spines.top": False, "axes.spines.right": False,
            "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
            "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.8,
            "legend.frameon": False, "lines.linewidth": 2,
        }
    )


def thousands(value: float, _=None) -> str:
    return f"{value:,.0f}".replace(",", "\u202f")


def signed_percent(value: float, _=None) -> str:
    rounded = round(value)
    return f"{rounded:+d} %".replace("-", "\u2212") if rounded else "0 %"


def volume_axis(ax: Axes, label: str = "Véhicules par heure") -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(thousands))
    ax.grid(axis="y")
    ax.set_ylabel(label)
