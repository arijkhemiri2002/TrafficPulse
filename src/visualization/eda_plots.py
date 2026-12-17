"""Figures de l'analyse exploratoire, construites à partir des tableaux agrégés."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

from src.visualization.style import (
    BLUE, GRID, INK, MONTHS, MUTED, NEGATIVE, ORANGE, POSITIVE, SEQUENTIAL, WEEKDAYS,
    apply_style, signed_percent, thousands, volume_axis,
)


def plot_distribution(data: pd.DataFrame, summary: pd.DataFrame, width: int = 250) -> Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(data["classe"], data["heures"], width=width * 0.9, align="edge", color=BLUE)
    median = summary["mediane"].iloc[0]
    ax.axvline(median, color=INK, linewidth=1.2, linestyle="--")
    ax.annotate(f"Médiane : {thousands(median)}", (median, ax.get_ylim()[1]), xytext=(6, -10),
                textcoords="offset points")
    volume_axis(ax, "Nombre d'heures")
    ax.xaxis.set_major_formatter(FuncFormatter(thousands))
    ax.set_xlabel("Véhicules par heure")
    ax.set_title("Distribution du volume horaire de trafic")
    return fig


def plot_hourly_profile(data: pd.DataFrame) -> Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for flag, color, label in (
        (0, BLUE, "Jours ouvrés"),
        (1, ORANGE, "Week-ends et jours fériés"),
    ):
        part = data[data["jour_non_ouvre"] == flag]
        ax.plot(part["hour"], part["volume"], color=color, label=label)
    volume_axis(ax)
    ax.set_ylim(0, data["volume"].max() * 1.2)  # place réservée à la légende
    ax.set_xticks(range(0, 24, 2), [f"{hour} h" for hour in range(0, 24, 2)])
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Volume moyen selon l'heure de la journée")
    return fig


def plot_heatmap(data: pd.DataFrame) -> Figure:
    apply_style()
    grid = data.pivot(index="day_of_week", columns="hour", values="volume")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    sns.heatmap(grid, cmap=SEQUENTIAL, linewidths=1, linecolor="white", ax=ax,
                yticklabels=WEEKDAYS,
                cbar_kws={"label": "Véhicules par heure", "format": FuncFormatter(thousands)})
    ax.set(xlabel="Heure", ylabel="")
    ax.set_title("Volume moyen par jour et par heure (hors jours fériés)")
    return fig


def plot_monthly_series(data: pd.DataFrame) -> Figure:
    apply_style()
    # L'index complet fait apparaître les mois absents comme une interruption.
    months = pd.date_range(data["mois"].min(), data["mois"].max(), freq="MS")
    series = data.set_index(pd.to_datetime(data["mois"])).reindex(months)
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 5), sharex=True, height_ratios=[2.2, 1], layout="constrained"
    )
    top.plot(months, series["volume"], color=BLUE, marker="o", markersize=3.5)
    volume_axis(top)
    top.set_ylim(bottom=0)
    top.set_title("Volume moyen par mois")
    bottom.bar(months, series["couverture"].fillna(0), width=25, color=BLUE)
    bottom.yaxis.set_major_formatter(PercentFormatter(1))
    bottom.set_ylim(0, 1)
    bottom.grid(axis="y")
    bottom.set_title("Part des heures disponibles dans le mois")
    return fig


def plot_calendar_averages(by_weekday: pd.DataFrame, by_month: pd.DataFrame) -> Figure:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True, width_ratios=[7, 12],
                             layout="constrained")
    panels = (
        (by_weekday["volume"], [name[:3] for name in WEEKDAYS], "Par jour de la semaine"),
        (by_month["volume"], MONTHS, "Par mois"),
    )
    for ax, (values, labels, title) in zip(axes, panels):
        ax.bar(labels, values, width=0.7, color=BLUE)
        volume_axis(ax, "")
        ax.set_title(title)
    axes[0].set_ylabel("Véhicules par heure (moyenne)")
    return fig


def _deviation_bars(ax: Axes, labels: list[str], values: pd.Series) -> None:
    colors = np.where(values < 0, NEGATIVE, POSITIVE)
    bars = ax.barh(labels, values, height=0.65, color=colors)
    ax.bar_label(bars, labels=[signed_percent(value) for value in values], padding=4, color=INK)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.margins(x=0.18)
    ax.xaxis.set_major_formatter(FuncFormatter(signed_percent))
    ax.grid(axis="x", color=GRID)
    ax.spines[["left", "bottom"]].set_visible(False)


def plot_weather_effect(data: pd.DataFrame) -> Figure:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True, sharex=True,
                             layout="constrained")
    for ax, column, title in (
        (axes[0], "ecart_brut", "Écart brut à la moyenne générale"),
        (axes[1], "ecart_ajuste", "Écart à jour et heure identiques"),
    ):
        _deviation_bars(ax, list(data["weather_main"]), data[column])
        ax.set_title(title)
    return fig


def plot_temperature_effect(data: pd.DataFrame) -> Figure:
    apply_style()
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = np.where(data["ecart_ajuste"] < 0, NEGATIVE, POSITIVE)
    ax.bar(data["tranche"], data["ecart_ajuste"], width=4.5, align="edge", color=colors)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.yaxis.set_major_formatter(FuncFormatter(signed_percent))
    ax.grid(axis="y")
    ax.set_xlabel("Température (°C, tranches de 5 °C)")
    ax.set_title("Effet de la température, à jour et heure identiques")
    return fig


def plot_holiday_effect(data: pd.DataFrame) -> Figure:
    apply_style()
    ordered = data.sort_values("ecart_ajuste", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    _deviation_bars(ax, list(ordered["evenement"]), ordered["ecart_ajuste"])
    ax.set_title("Écart de trafic des jours fériés, à jour et heure identiques")
    return fig
