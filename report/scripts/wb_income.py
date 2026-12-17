"""World Bank income group (FY2026) of the countries given by the screening LLM.

The official list is report/data/wb_income_fy2026.csv: FY2026 column of the World
Bank historical classification file (OGHIST, https://ddh-openapi.worldbank.org/
resources/DR0095334/download) and FY2027 column of CLASS.xlsx
(https://ddh-openapi.worldbank.org/resources/DR0095333/download), both downloaded
on 17 December 2026. Economies without an FY2026 group (Ethiopia, Venezuela) get
their FY2027 group.

The country text is decoded with src.catalogue.vocab.countries_from, which also
repairs the screening export where the string was split into letters
("C; h; i; n; a").
"""
import os
import re
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.catalogue.vocab import COUNTRIES, countries_from   # noqa: E402

LONG = {"L": "Low", "LM": "Lower-middle", "UM": "Upper-middle", "H": "High"}
FY27 = {"Low income": "L", "Lower middle income": "LM", "Upper middle income": "UM",
        "High income": "H"}
WB_ALIAS = {"Bolivia": "BOL", "Congo": "COG", "Côte d'Ivoire": "CIV", "Czechia": "CZE",
            "Democratic Republic of the Congo": "COD", "Egypt": "EGY", "Gambia": "GMB",
            "Hong Kong": "HKG", "Iran": "IRN", "Kyrgyzstan": "KGZ", "Laos": "LAO",
            "Micronesia": "FSM", "North Korea": "PRK", "Palestine": "PSE", "Russia": "RUS",
            "Sao Tome and Principe": "STP", "South Korea": "KOR", "Syria": "SYR",
            "Taiwan": "TWN", "Turkey": "TUR", "Venezuela": "VEN", "Vietnam": "VNM",
            "Yemen": "YEM", "Somaliland": "SOM", "Somalia": "SOM"}


def norm(x):
    x = unicodedata.normalize("NFKD", str(x)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", " ", x.replace("-", " ")).split()


WB = pd.read_csv("report/data/wb_income_fy2026.csv")
_by_name = {" ".join(norm(n)): c for n, c in zip(WB["economy"], WB["code"])}
CODE = {c: WB_ALIAS.get(c) or _by_name.get(" ".join(norm(c))) for c in COUNTRIES}
_fy26 = dict(zip(WB["code"], WB["income_fy2026"]))
_fy27 = dict(zip(WB["code"], WB["income_fy2027"]))
NO_FY26 = {}          # country -> FY2027 code used instead


def group_of(country):
    code = CODE.get(country)
    if not code:
        return None
    g = _fy26.get(code)
    if isinstance(g, str):
        return LONG[g]
    g27 = FY27.get(_fy27.get(code))
    NO_FY26[country] = g27
    return LONG[g27] if g27 else None


def income(raw):
    """Income group of a paper: one group, 'Several groups' or 'Not stated'."""
    cs = countries_from(raw if isinstance(raw, str) else "")[0]
    gs = {group_of(c) for c in cs} - {None}
    if not gs:
        return "Not stated"
    return gs.pop() if len(gs) == 1 else "Several groups"
