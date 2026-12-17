"""Figures d'évaluation des modèles et de la congestion."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from src.visualization.style import (
    BLUE, INK, LEVEL_COLORS, MUTED, ORANGE, SEQUENTIAL, apply_style, thousands, volume_axis,
)


def plot_model_comparison(validation: pd.DataFrame) -> Figure:
    """Meilleure configuration de chaque modèle, sur la validation."""
    apply_style()
    best = validation.loc[validation.groupby("modele")["rmse"].idxmin()]
    best = best.sort_values("rmse", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.2), sharey=True, layout="constrained")
    panels = (("mae", "MAE (véhicules/h)"), ("rmse", "RMSE (véhicules/h)"), ("r2", "R²"))
    for ax, (column, title) in zip(axes, panels):
        colors = [MUTED if name.startswith("Référence") else BLUE for name in best["modele"]]
        bars = ax.barh(best["modele"], best[column], height=0.6, color=colors)
        labels = [f"{v:.3f}".replace(".", ",") if column == "r2" else thousands(v) for v in best[column]]
        ax.bar_label(bars, labels=labels, padding=4, color=INK)
        ax.set_title(title)
        ax.margins(x=0.2)
        ax.xaxis.set_visible(False)
        ax.spines[["left", "bottom"]].set_visible(False)
    return fig


def plot_test_period(predictions: pd.DataFrame, start: str, days: int = 14) -> Figure:
    """Volumes réels et prédits sur quelques jours du test."""
    apply_style()
    dates = pd.to_datetime(predictions["date_time"])
    series = predictions.set_index(dates)
    window = pd.date_range(start, periods=24 * days, freq="h")
    series = series.reindex(window)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(window, series["traffic_volume"], color=BLUE, label="Réel")
    ax.plot(window, series["prediction"], color=ORANGE, linewidth=1.6, label="Prédit")
    volume_axis(ax)
    ax.set_ylim(0, series[["traffic_volume", "prediction"]].max().max() * 1.2)
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Volumes réels et prédits sur deux semaines du test")
    return fig


def plot_error_by_hour(errors: pd.DataFrame) -> Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(errors["hour"], errors["mae"], width=0.75, color=BLUE)
    volume_axis(ax, "Erreur absolue moyenne")
    ax.set_xticks(range(0, 24, 2), [f"{hour} h" for hour in range(0, 24, 2)])
    ax.set_title("Erreur sur le test selon l'heure")
    return fig


def plot_importance(importance: pd.DataFrame) -> Figure:
    apply_style()
    labels = {
        "hour": "Heure", "day_of_week": "Jour de la semaine", "is_weekend": "Week-end",
        "is_holiday": "Jour férié", "month": "Mois", "day": "Jour du mois",
        "temp_imputed": "Température", "clouds_all_imputed": "Nuages", "weather_index": "Météo",
    }
    data = importance.sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 3.8))
    bars = ax.barh(data["variable"].replace(labels), data["importance"], height=0.65, color=BLUE)
    ax.bar_label(bars, labels=[f"{100 * v:.1f} %".replace(".", ",") for v in data["importance"]],
                 padding=4, color=INK)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
    ax.xaxis.set_visible(False)
    ax.margins(x=0.12)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_title("Importance des variables dans le modèle retenu")
    return fig


def plot_confusion_matrices(matrices: dict[str, pd.DataFrame]) -> Figure:
    """Matrices en % du niveau réel, avec l'effectif de chaque case."""
    apply_style()
    fig, axes = plt.subplots(
        1, len(matrices), figsize=(5.6 * len(matrices), 4.2), squeeze=False, layout="constrained"
    )
    for ax, (title, table) in zip(axes[0], matrices.items()):
        counts = table.set_index("niveau_reel")
        shares = counts.div(counts.sum(axis=1), axis=0)
        texts = shares.map(lambda v: f"{100 * v:.1f} %".replace(".", ","))
        texts = texts + "\n(" + counts.map(thousands) + ")"
        sns.heatmap(shares, annot=texts, fmt="", cmap=SEQUENTIAL, vmin=0, vmax=1, cbar=False,
                    linewidths=2, linecolor="white", ax=ax)
        ax.set(xlabel="Niveau prédit", ylabel="Niveau réel")
        ax.set_title(title)
    return fig


def plot_levels_by_hour(data: pd.DataFrame) -> Figure:
    """Part de chaque niveau de congestion selon l'heure."""
    apply_style()
    fig, ax = plt.subplots(figsize=(10, 4))
    bottom = pd.Series(0.0, index=data.index)
    for level, color in LEVEL_COLORS.items():
        ax.bar(data["hour"], data[level], bottom=bottom, width=0.85, color=color, label=level,
               edgecolor="white", linewidth=1)
        bottom += data[level]
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.0f} %"))
    ax.set_xticks(range(0, 24, 2), [f"{hour} h" for hour in range(0, 24, 2)])
    ax.set_ylim(0, 1)
    ax.legend(title="Congestion", loc="center left", bbox_to_anchor=(1.01, 0.5), reverse=True)
    ax.set_title("Niveaux de congestion selon l'heure (train)")
    return fig
