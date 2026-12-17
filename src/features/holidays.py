"""Calendrier des jours fériés américains présents dans le dataset.

Le dataset ne signale un jour férié que sur la ligne de minuit. Le calculer à
partir de la date donne l'information à toutes les heures, même si la ligne de
minuit manque, et fonctionne aussi pour une date saisie ou reçue en continu.

La « State Fair » du dataset n'est pas un jour férié et est donc exclue.
"""

from datetime import date, timedelta

FIRST_YEAR, LAST_YEAR = 2012, 2035
MONDAY, THURSDAY = 0, 3


def _observed(day: date) -> date:
    """Un jour férié tombant un week-end est reporté au vendredi ou au lundi."""
    return day + timedelta(days={5: -1, 6: 1}.get(day.weekday(), 0))


def _nth_weekday(year: int, month: int, weekday: int, rank: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (rank - 1))


def holidays_of_year(year: int) -> dict[date, str]:
    """Jours fériés (dates observées) d'une année, avec les noms du dataset."""
    last_monday_of_may = _nth_weekday(year, 6, MONDAY, 1) - timedelta(days=7)
    return {
        _observed(date(year, 1, 1)): "New Years Day",
        _nth_weekday(year, 1, MONDAY, 3): "Martin Luther King Jr Day",
        _nth_weekday(year, 2, MONDAY, 3): "Washingtons Birthday",
        last_monday_of_may: "Memorial Day",
        _observed(date(year, 7, 4)): "Independence Day",
        _nth_weekday(year, 9, MONDAY, 1): "Labor Day",
        _nth_weekday(year, 10, MONDAY, 2): "Columbus Day",
        _observed(date(year, 11, 11)): "Veterans Day",
        _nth_weekday(year, 11, THURSDAY, 4): "Thanksgiving Day",
        _observed(date(year, 12, 25)): "Christmas Day",
    }


def holiday_calendar(first: int = FIRST_YEAR, last: int = LAST_YEAR) -> dict[date, str]:
    """Calendrier complet entre deux années incluses."""
    calendar: dict[date, str] = {}
    for year in range(first, last + 1):
        calendar.update(holidays_of_year(year))
    return dict(sorted(calendar.items()))
