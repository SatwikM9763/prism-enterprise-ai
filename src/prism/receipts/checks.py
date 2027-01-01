"""Compare a receipt with the limits in the policies.

No AI model is used here. Comparing two numbers is something plain code always gets right, and a
small model does not. Each limit is read from its policy sentence every time, so changing a limit
in the policy changes the check, and the sentence can be shown as the source.

PRISM says "problem" or "fits" only when that is true whichever way the missing details turn out.
The one thing it assumes is that a meal is for one person, and it says so. If the answer depends
on something the receipt does not show, a person is asked to check it. If two policies give
different answers, both are shown.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal

from prism.answering import Citation
from prism.models import Chunk
from prism.receipts.reader import Receipt, ReceiptItem, parse_date

PROBLEM = "problem"
DISAGREE = "conflict"
CHECK = "check"
FITS = "fits"
VERDICTS = (PROBLEM, DISAGREE, CHECK, FITS)  # Most serious first.


@dataclass(frozen=True, slots=True)
class Finding:
    topic: str
    verdict: str
    text: str
    citations: tuple[Citation, ...] = ()


_RUPEES = r"₹(\d[\d,]*)"
# The wording that holds each limit. If a policy is reworded so that its rule is no longer found,
# PRISM says so instead of using an old number.
_RULES = {
    "hotel": rf"hotel limit is {_RUPEES} in metro cities and {_RUPEES} in all other Indian cities",
    "hotel abroad": r"For international trips, the travel desk sets the limit",
    "meals": rf"daily meal allowance is {_RUPEES} for domestic travel and USD (\d+) for inter",
    "alcohol": r"Alcohol is not reimbursable",
    "taxi": r"may claim taxis and ride-hailing trips between",
    "own car": rf"Personal cars .* reimbursed at {_RUPEES} per kilometre",
    "fines": r"Parking fines and traffic penalties are never reimbursed",
    "travel desk": r"flights and trains must be booked through the company travel desk",
    "itemised": rf"itemised receipt is required for every expense above {_RUPEES}",
    "card receipt": rf"Receipts are required for corporate card purchases above {_RUPEES}",
    "claim deadline": r"claims must be submitted within (\d+) days of",
    "purchase deadline": r"must submit the claim within (\d+) days of the purchase",
    "large claim": rf"Claims above {_RUPEES} also need the approval of the department head",
    "manager": rf"Purchases up to {_RUPEES} need the approval of the reporting manager",
    "department head": rf"Purchases above {_RUPEES} and up to {_RUPEES} need the approval of",
    "finance chief": rf"Anything above {_RUPEES} needs the approval of the Chief Financial",
    "quotes": rf"written quotes are required for any purchase above {_RUPEES}",
}

# The policy does not say which cities are metros. Everyone counts these four, and some lists add
# the next four, so PRISM asks a person about those instead of choosing.
_METROS = {"Delhi", "Mumbai", "Kolkata", "Chennai"}
_MAYBE_METROS = {"Bengaluru", "Hyderabad", "Pune", "Ahmedabad"}
# fmt: off
_OTHER_CITIES = {
    "Agra", "Amritsar", "Aurangabad", "Bhopal", "Bhubaneswar", "Chandigarh", "Coimbatore",
    "Dehradun", "Goa", "Gurugram", "Guwahati", "Indore", "Jaipur", "Jodhpur", "Kanpur", "Kochi",
    "Kozhikode", "Lucknow", "Madurai", "Mangaluru", "Mysuru", "Nagpur", "Nashik", "Noida",
    "Patna", "Puducherry", "Raipur", "Rajkot", "Ranchi", "Shimla", "Surat", "Thiruvananthapuram",
    "Tirupati", "Udaipur", "Vadodara", "Varanasi", "Vijayawada", "Visakhapatnam", "Warangal",
}
# fmt: on
_OLD_NAMES = {
    "Bombay": "Mumbai",
    "Calcutta": "Kolkata",
    "Madras": "Chennai",
    "Bangalore": "Bengaluru",
    "Cochin": "Kochi",
    "Gurgaon": "Gurugram",
    "Mysore": "Mysuru",
    "Mangalore": "Mangaluru",
    "Pondicherry": "Puducherry",
    "Trivandrum": "Thiruvananthapuram",
    "Vizag": "Visakhapatnam",
}
_INDIAN = {name: name for name in _METROS | _MAYBE_METROS | _OTHER_CITIES} | _OLD_NAMES
_ABROAD = (
    "Abu Dhabi|Amsterdam|Bangkok|Barcelona|Berlin|Boston|Chicago|Colombo|Dhaka|Doha|Dubai|Dublin|"
    "Frankfurt|Hong Kong|Kathmandu|Kuala Lumpur|London|Madrid|Melbourne|Milan|New York|Paris|Rome|"
    "San Francisco|Seattle|Seoul|Shanghai|Singapore|Sydney|Tokyo|Toronto|Zurich|"
    "Australia|Canada|France|Germany|Italy|Japan|Nepal|Spain|Sri Lanka|Switzerland|UAE|UK|USA"
)

_ROOM = re.compile(r"\b(?:rooms?|suite|stay|accommodation|lodging|nights?)\b", re.IGNORECASE)
_NOT_ROOM = re.compile(r"\b(?:service|dining)\b", re.IGNORECASE)
_HOTEL_TAX = re.compile(r"\b(?:[csi]?gst|vat|tax(?:es)?)\b", re.IGNORECASE)
_ARRIVE = re.compile(r"\b(?:check\s?-?in|arrival)\b", re.IGNORECASE)
_LEAVE = re.compile(r"\b(?:check\s?-?out|departure)\b", re.IGNORECASE)
_QUANTITY = re.compile(r"^(\d+)\s*(?:x|×|\*|nos?\.?)\s", re.IGNORECASE)
_FUEL = re.compile(r"\b(?:petrol|diesel|fuel|cng)\b", re.IGNORECASE)
_BOOKED = re.compile(r"\b(?:trains?|rail|railways?|flights?|airlines?|airways|pnr)\b", re.I)
_TAXI = re.compile(r"\b(?:cabs?|taxis?|rides?|autos?|trip|uber|ola|rapido)\b", re.IGNORECASE)
_FINE = re.compile(r"\b(?:fines?|penalt(?:y|ies)|challan)\b", re.IGNORECASE)


class _RuleMissing(ValueError):
    pass


def money(amount: Decimal, currency: str | None = "INR") -> str:
    """Write rupees the Indian way, such as ₹1,25,000. Whole amounts have no decimals."""
    whole, _, cents = f"{abs(amount):.2f}".partition(".")
    cents = "" if cents == "00" else f".{cents}"
    sign = "-" if amount < 0 else ""
    if currency != "INR":
        return f"{sign}{currency + ' ' if currency else ''}{int(whole):,}{cents}"
    head, tail = whole[:-3], whole[-3:]
    head = re.sub(r"(?<=\d)(?=(?:\d\d)+$)", ",", head)
    return f"{sign}₹{head + ',' if head else ''}{tail}{cents}"


def _day(value: date) -> str:
    return f"{value.day} {value:%B %Y}"


def _total(parts: Iterable[ReceiptItem]) -> Decimal:
    return sum((part.amount for part in parts), Decimal(0))


@dataclass(frozen=True, slots=True)
class _Place:
    in_india: bool | None  # None when the receipt does not settle it.
    city: str | None


def _place(receipt: Receipt) -> _Place:
    """Find the city in the printed rows, leaving out what was bought."""
    bought = {part.row for part in (*receipt.items, *receipt.extras)}
    text = "\n".join(row for row in receipt.rows if row not in bought)
    cities = {
        city for name, city in _INDIAN.items() if re.search(rf"\b{name}\b", text, re.IGNORECASE)
    }
    abroad = re.search(rf"\b(?:{_ABROAD})\b", text, re.IGNORECASE) is not None
    foreign_money = receipt.currency not in (None, "INR")
    if cities and (abroad or foreign_money):
        return _Place(None, None)
    if abroad or foreign_money:
        return _Place(False, None)
    if not cities and receipt.currency is None:
        return _Place(None, None)
    return _Place(True, cities.pop() if len(cities) == 1 else None)


def _nights(receipt: Receipt) -> int | None:
    """Count the nights from the dates and from words such as "2 nights". They must agree."""
    found = {int(n) for row in receipt.rows for n in re.findall(r"\b(\d+)\s*nights?\b", row, re.I)}
    arrive = next((d for r in receipt.rows if _ARRIVE.search(r) and (d := parse_date(r))), None)
    leave = next((d for r in receipt.rows if _LEAVE.search(r) and (d := parse_date(r))), None)
    if arrive and leave:
        found.add((leave - arrive).days)
    return found.pop() if len(found) == 1 and min(found) > 0 else None


class PolicyChecker:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        sentences = [
            Citation(chunk, sentence)
            for chunk in chunks
            for sentence in re.split(r"(?<=[.!?])\s+", " ".join(chunk.text.split()))
        ]
        self._rules: dict[str, tuple[Citation, tuple[Decimal, ...]]] = {}
        for name, pattern in _RULES.items():
            found = [(s, m) for s in sentences if (m := re.search(pattern, s.quote))]
            if len(found) == 1:  # Two sentences with the same rule could hold different limits.
                sentence, match = found[0]
                limits = tuple(Decimal(g.replace(",", "")) for g in match.groups())
                self._rules[name] = (sentence, limits)

    def _rule(self, name: str) -> tuple[Citation, tuple[Decimal, ...]]:
        if name not in self._rules:
            raise _RuleMissing(name)
        return self._rules[name]

    def check(self, receipt: Receipt, today: date) -> list[Finding]:
        """Check one receipt. The most serious findings come first."""
        place = _place(receipt)
        # A receipt from Bengaluru with no currency printed is in rupees.
        in_rupees = receipt.currency == "INR" or (receipt.currency is None and place.in_india)
        checks = [("Alcohol", lambda: self._alcohol(receipt))]
        if receipt.adds_up:
            if receipt.kind == "hotel":
                checks.append(("Hotel limit", lambda: self._hotel(receipt, place, in_rupees)))
            elif receipt.kind == "meal":
                checks.append(("Meal allowance", lambda: self._meal(receipt, place, in_rupees)))
            elif receipt.kind == "other":
                checks.append(("Approval", lambda: self._approval(receipt, in_rupees)))
            if receipt.kind != "other":  # A purchase has its own approval limits.
                checks.append(("Approval", lambda: self._large_claim(receipt, in_rupees)))
        else:
            checks.append(("Amounts", lambda: self._unsure_amounts(receipt)))
        if receipt.kind == "transport":
            checks.append(("Travel", lambda: self._transport(receipt)))
        checks.append(("Items", lambda: self._other_items(receipt)))
        checks.append(("Itemised receipt", lambda: self._itemised(receipt, in_rupees)))
        checks.append(("Claim deadline", lambda: self._deadline(receipt, today)))

        findings = []
        for topic, run in checks:
            try:
                result = run()
            except _RuleMissing:
                text = "PRISM could not find this rule in the policies, so it did not check it."
                result = (CHECK, text)
            if result:
                verdict, text, *citations = result
                findings.append(Finding(topic, verdict, text, tuple(citations)))
        return sorted(findings, key=lambda finding: VERDICTS.index(finding.verdict))

    def _alcohol(self, receipt: Receipt):
        drinks = [item for item in receipt.items if item.alcohol]
        if not drinks:
            return None
        source, _ = self._rule("alcohol")
        names = ", ".join(item.name for item in drinks)
        amount = money(_total(drinks), receipt.currency)
        return PROBLEM, f"Leave out {names} ({amount}). Alcohol is not paid back.", source

    def _hotel(self, receipt: Receipt, place: _Place, in_rupees: bool):
        if place.in_india is False:
            source, _ = self._rule("hotel abroad")
            text = "This hotel is outside India. The policy gives no amount, so ask the travel desk"
            return CHECK, f"{text} what limit it set for this city.", source
        source, (metro_limit, other_limit) = self._rule("hotel")
        if not in_rupees:
            return CHECK, "PRISM could not tell which country this hotel is in.", source
        rooms = [i for i in receipt.items if _ROOM.search(i.name) and not _NOT_ROOM.search(i.name)]
        if not rooms:
            return CHECK, "PRISM could not tell which amount is for the room.", source

        # A receipt often leaves something open, so work out the lowest and highest possible
        # price of one room for one night. A limit settles the question only if both agree.
        cost, nights = _total(rooms), _nights(receipt)
        printed = "\n".join(receipt.rows)
        quantities = [int(m[1]) for item in rooms if (m := _QUANTITY.search(item.row))]
        quantities += [int(n) for n in re.findall(r"\b(\d+)\s*rooms\b", printed, re.I)]
        several_rooms = any(n > 1 and n != nights for n in quantities)
        unknown = []
        if nights is None:
            unknown.append("how many nights it covers")
        if several_rooms:
            unknown.append("how many rooms it covers")
        discounts = _total(extra for extra in receipt.extras if extra.amount < 0)
        taxed = any(_HOTEL_TAX.search(extra.name) for extra in receipt.extras)
        if not taxed:
            unknown.append("whether the price includes tax")
        highest = cost / (nights or 1)
        lowest = Decimal(0) if unknown else (cost + discounts) / nights

        note = ""
        if place.city in _METROS:
            limits, where = (metro_limit,), f"for {place.city}"
        elif place.city in _OTHER_CITIES:
            limits, where = (other_limit,), f"for {place.city}"
        else:
            limits, where = (other_limit, metro_limit), "in India"
            note = (
                f"The policy does not say if {place.city} is a metro city."
                if place.city
                else "PRISM could not tell which city this is."
            )
        price = f"{money(highest)} a night before tax"
        if highest <= min(limits):
            if nights is None:
                price = f"{money(cost)} for the room"
            limit = f"{money(min(limits))} limit"
            limit += ", the lowest one in India" if note else f" {where}"
            return FITS, f"{price} is within the {limit}.", source
        if lowest > max(limits):
            over = money(highest - max(limits))
            limit = f"{'highest ' if note else ''}limit {where}"
            text = f"{price} is {over} over the {money(max(limits))} {limit}."
            return PROBLEM, text, source
        if unknown:
            text = f"The receipt does not show {' or '.join(unknown)}"
            text += f", so PRISM cannot compare {money(cost)} for the room with the nightly limit."
            return CHECK, text, source
        if note:
            text = f"{price} is over the {money(other_limit)} limit but within the "
            return CHECK, f"{text}{money(metro_limit)} metro limit. {note}", source
        text = f"{price} is over the {money(max(limits))} limit {where}, but there is a discount"
        return CHECK, f"{text} and PRISM cannot tell if it is for the room.", source

    def _meal(self, receipt: Receipt, place: _Place, in_rupees: bool):
        source, (domestic, abroad) = self._rule("meals")
        if in_rupees and place.in_india:
            limit, currency = domestic, "INR"
        elif receipt.currency == "USD" and place.in_india is False:
            limit, currency = abroad, "USD"
        elif place.in_india is False:
            text = f"The allowance abroad is {money(abroad, 'USD')} a day. This receipt is not in"
            return CHECK, f"{text} US dollars, so someone needs to convert it.", source
        else:
            return CHECK, "PRISM could not tell if this meal was in India or abroad.", source
        drinks = _total(item for item in receipt.items if item.alcohol)
        food = _total(item for item in receipt.items if not item.alcohol)
        discounts = _total(extra for extra in receipt.extras if extra.amount < 0)
        # Nobody can say how much of the tax or discount belongs to the drinks, so use a range.
        ends = (receipt.total - drinks, food + discounts) if drinks else (receipt.total,) * 2
        lowest, highest = min(ends), max(ends)
        if highest <= 0:
            return None
        start = "Without the alcohol, " if drinks else ""
        allowance = f"{money(limit, currency)} daily allowance"
        if highest <= limit:
            text = f"{start}{money(highest, currency)} is within the {allowance}."
            return FITS, f"{text} Your other meals that day count towards it too.", source
        if lowest > limit:
            over = f"{money(lowest - limit, currency)} over the {allowance}"
            text = f"{start}{money(lowest, currency)} is {over} for one person."
            return PROBLEM, f"{text} The receipt does not say how many people ate.", source
        text = f"{start}this is close to the {allowance}, and it depends on how the tax is shared."
        return CHECK, text, source

    def _approval(self, receipt: Receipt, in_rupees: bool):
        manager, (small,) = self._rule("manager")
        if not in_rupees:
            return CHECK, "The approval limits are in rupees and this receipt is not.", manager
        amount = money(receipt.total)
        if receipt.total <= small:
            return FITS, f"{amount} needs only your reporting manager's approval.", manager
        head, (_, large) = self._rule("department head")
        chief, _ = self._rule("finance chief")
        quotes, (competitive,) = self._rule("quotes")
        if receipt.total <= large:
            who, source = "department head", head
        else:
            who, source = "Chief Financial Officer", chief
        text = f"{amount} needs the approval of the {who}."
        if receipt.total <= competitive:
            return CHECK, text, source
        return CHECK, f"{text} It also needs three written quotes.", source, quotes

    def _large_claim(self, receipt: Receipt, in_rupees: bool):
        source, (limit,) = self._rule("large claim")
        if not in_rupees or receipt.total <= limit:
            return None
        text = f"{money(receipt.total)} is above {money(limit)}, so the department head must"
        return CHECK, f"{text} approve it too.", source

    def _unsure_amounts(self, receipt: Receipt):
        if receipt.items:
            reason = "The amounts on this receipt do not add up to its total"
        else:
            reason = "PRISM found a total but no items"
        return CHECK, f"{reason}, so PRISM did not compare them with any limit."

    def _transport(self, receipt: Receipt):
        fines = [item for item in receipt.items if _FINE.search(item.name)]
        if fines:
            source, _ = self._rule("fines")
            amount = money(_total(fines), receipt.currency)
            return PROBLEM, f"Leave out the fine ({amount}). Fines are never paid back.", source
        # The shop and items say more than the other rows: a taxi can stop at a railway station.
        bought = "\n".join((receipt.shop, *(item.name for item in receipt.items)))
        found = []
        for text in (bought, "\n".join(receipt.rows)):
            found = found or [
                pattern for pattern in (_FUEL, _BOOKED, _TAXI) if pattern.search(text)
            ]
        if found == [_FUEL]:
            source, (rate,) = self._rule("own car")
            reply = f"For your own car, the policy pays {money(rate)} per kilometre. A fuel bill"
            return CHECK, f"{reply} does not show the distance.", source
        if found == [_BOOKED]:
            source, _ = self._rule("travel desk")
            reply = "Flights and trains must be booked through the travel desk. The receipt does"
            return CHECK, f"{reply} not show if this one was.", source
        if found == [_TAXI]:
            source, _ = self._rule("taxi")
            reply = "There is no money limit for taxis, but only trips between the airport, hotel"
            return CHECK, f"{reply} and work site are covered. Check that this was one.", source
        return CHECK, "PRISM could not tell what kind of travel this was."

    def _other_items(self, receipt: Receipt):
        """Say what was not checked, so that a receipt without problems is not misleading."""
        if receipt.kind == "other":
            text = "PRISM checks the amount and date of a purchase, not what was bought."
            return CHECK, f"{text} Ask it a question about the item above."
        if receipt.kind != "hotel":
            return None
        others = [
            f"{item.name} ({money(item.amount, receipt.currency)})"
            for item in receipt.items
            if not item.alcohol and (not _ROOM.search(item.name) or _NOT_ROOM.search(item.name))
        ]
        if not others:
            return None
        return CHECK, f"PRISM did not check {', '.join(others)}. Only the room has a hotel limit."

    def _itemised(self, receipt: Receipt, in_rupees: bool):
        source, (limit,) = self._rule("itemised")
        if not in_rupees or receipt.total <= limit:
            return None
        if receipt.items:
            return FITS, f"It lists what was bought, as required above {money(limit)}.", source
        text = f"An itemised receipt is needed above {money(limit)}, and PRISM found no items."
        card, (card_limit,) = self._rule("card receipt")
        if receipt.total > card_limit:
            return CHECK, text, source
        text = f"{text} For a corporate card, another policy asks for receipts only above"
        return DISAGREE, f"{text} {money(card_limit)}.", source, card

    def _deadline(self, receipt: Receipt, today: date):
        travel, (long,) = self._rule("claim deadline")
        purchase, (short,) = self._rule("purchase deadline")
        sources = (travel, purchase)
        if receipt.date is None:
            return CHECK, "PRISM found no date, so it cannot check the claim deadline.", *sources
        if receipt.date > today:
            text = f"The date reads as {_day(receipt.date)}, which has not happened yet."
            return CHECK, f"{text} Check it on the receipt.", *sources
        rules = sorted([(int(long), travel), (int(short), purchase)], key=lambda rule: rule[0])
        (first, _), (last, _) = rules
        age = (today - receipt.date).days
        first_day, last_day = (receipt.date + timedelta(days=n) for n in (first, last))
        if age > last:
            text = f"This is {age} days old. Even the longer deadline of {last} days ended on "
            text += f"{_day(last_day)}."
            return PROBLEM, text, *sources
        if age <= first:
            text = f"Claim it by {_day(first_day)}. That meets both the {first}-day and {last}-day "
            text += "deadlines."
            return FITS, text, *sources
        parts = [f"{source.chunk.metadata.title}: {days} days" for days, source in rules]
        text = f"This is {age} days old and the policies give different deadlines. "
        text += f"{'. '.join(parts)}, which ends on {_day(last_day)}. Ask Finance which applies."
        return DISAGREE, text, *sources


def headline(findings: Sequence[Finding]) -> str:
    """Sum up the findings in a few words."""
    counts = {verdict: sum(f.verdict == verdict for f in findings) for verdict in VERDICTS}
    if counts[PROBLEM]:
        return f"{counts[PROBLEM]} problem{'s' if counts[PROBLEM] > 1 else ''} found"
    if counts[DISAGREE]:
        return "Two policies disagree about this"
    if counts[CHECK]:
        return "No problem found, but a person should check"
    return "This fits the rules PRISM checked"
