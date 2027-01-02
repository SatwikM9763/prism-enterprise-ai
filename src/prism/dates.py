"""Read dates the way they are written in India."""

import re
from datetime import date

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_DATES = (
    re.compile(r"\b(?P<y>\d{4})-(?P<m>\d{1,2})-(?P<d>\d{1,2})\b"),
    # Day first, as written in India. 05/12/2026 is 5 December.
    re.compile(r"\b(?P<d>\d{1,2})[/.-](?P<m>\d{1,2})[/.-](?P<y>\d{4}|\d{2})\b"),
    re.compile(r"\b(?P<d>\d{1,2})[\s-]*(?P<m>[A-Za-z]{3,9})[\s,.-]*(?P<y>\d{4}|\d{2})\b"),
    re.compile(r"\b(?P<m>[A-Za-z]{3,9})\.?\s*(?P<d>\d{1,2})\s*,\s*(?P<y>\d{4})\b"),
)


def parse_date(text: str) -> date | None:
    """Return the first real date in the text."""
    for pattern in _DATES:
        for match in pattern.finditer(text):
            month = match["m"][:3].lower()
            year = int(match["y"]) + (2000 if len(match["y"]) == 2 else 0)
            try:
                number = int(month) if month.isdigit() else _MONTHS.index(month) + 1
                return date(year, number, int(match["d"]))
            except ValueError:
                continue
    return None
