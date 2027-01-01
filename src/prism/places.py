"""What PRISM knows about cities, kept in one place for receipts and written answers.

The hotel policy has one limit for metro cities and another for the rest of India, but it never
lists the metros. The project owner chose the six below. Lists differ on Pune and Ahmedabad, so
PRISM does not decide for those two.
"""

import re

METROS = frozenset({"Delhi", "Mumbai", "Kolkata", "Chennai", "Hyderabad", "Bengaluru"})
MAYBE_METROS = frozenset({"Pune", "Ahmedabad"})
# fmt: off
OTHER_CITIES = frozenset({
    "Agra", "Amritsar", "Aurangabad", "Bhopal", "Bhubaneswar", "Chandigarh", "Coimbatore",
    "Dehradun", "Goa", "Gurugram", "Guwahati", "Indore", "Jaipur", "Jodhpur", "Kanpur", "Kochi",
    "Kozhikode", "Lucknow", "Madurai", "Mangaluru", "Mysuru", "Nagpur", "Nashik", "Noida",
    "Patna", "Puducherry", "Raipur", "Rajkot", "Ranchi", "Shimla", "Surat", "Thiruvananthapuram",
    "Tirupati", "Udaipur", "Vadodara", "Varanasi", "Vijayawada", "Visakhapatnam", "Warangal",
})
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
_INDIAN = {name: name for name in METROS | MAYBE_METROS | OTHER_CITIES} | _OLD_NAMES
_ABROAD = (
    "Abu Dhabi|Amsterdam|Bangkok|Barcelona|Berlin|Boston|Chicago|Colombo|Dhaka|Doha|Dubai|Dublin|"
    "Frankfurt|Hong Kong|Kathmandu|Kuala Lumpur|London|Madrid|Melbourne|Milan|New York|Paris|Rome|"
    "San Francisco|Seattle|Seoul|Shanghai|Singapore|Sydney|Tokyo|Toronto|Zurich|"
    "Australia|Canada|France|Germany|Italy|Japan|Nepal|Spain|Sri Lanka|Switzerland|UAE|UK|USA"
)


def indian_cities(text: str) -> set[str]:
    """Every Indian city named in the text, by its current name."""
    return {
        city for name, city in _INDIAN.items() if re.search(rf"\b{name}\b", text, re.IGNORECASE)
    }


def places_abroad(text: str) -> set[str]:
    return set(re.findall(rf"\b(?:{_ABROAD})\b", text, re.IGNORECASE))
