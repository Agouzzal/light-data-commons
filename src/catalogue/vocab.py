"""Controlled vocabularies used only at catalogue-indexing time.

Nothing here is written back into the DataCards: these are derived, rule-based facets
(countries normalised from the screening free text, medical domains from keywords,
organisations from affiliations) and are labelled as such in the interface.
"""
import re

# Canonical country name -> extra aliases (matched case-insensitively, whole words).
COUNTRIES = {
    "Afghanistan": [], "Albania": [], "Algeria": [], "Angola": [], "Argentina": [],
    "Armenia": [], "Australia": [], "Austria": [], "Azerbaijan": [], "Bahrain": [],
    "Bangladesh": [], "Belarus": [], "Belgium": [], "Belize": [], "Benin": [], "Bhutan": [],
    "Bolivia": [], "Bosnia and Herzegovina": ["Bosnia"], "Botswana": [], "Brazil": ["Brasil"],
    "Bulgaria": [], "Burkina Faso": [], "Burundi": [], "Cabo Verde": ["Cape Verde"],
    "Cambodia": [], "Cameroon": [], "Canada": [], "Central African Republic": [], "Chad": [],
    "Chile": [], "China": ["PRC", "People's Republic of China", "mainland China"],
    "Colombia": [], "Comoros": [], "Congo": ["Republic of the Congo", "Congo-Brazzaville"],
    "Costa Rica": [], "Côte d'Ivoire": ["Cote d'Ivoire", "Ivory Coast", "Côte d’Ivoire"],
    "Croatia": [], "Cuba": [], "Czechia": ["Czech Republic"], "Denmark": [],
    "Democratic Republic of the Congo": ["DRC", "DR Congo", "Democratic Republic of Congo",
                                         "Congo-Kinshasa", "D.R. Congo"],
    "Djibouti": [], "Dominican Republic": [], "Ecuador": [], "Egypt": [], "El Salvador": [],
    "Equatorial Guinea": [], "Eritrea": [], "Eswatini": ["Swaziland"], "Ethiopia": [],
    "Fiji": [], "Finland": [], "France": [], "Gabon": [], "Gambia": ["The Gambia"],
    "Georgia": [], "Germany": [], "Ghana": [], "Greece": [], "Guatemala": [], "Guinea": [],
    "Guinea-Bissau": [], "Guyana": [], "Haiti": [], "Honduras": [], "Hong Kong": [],
    "Hungary": [], "India": [], "Indonesia": [], "Iran": ["Islamic Republic of Iran"],
    "Iraq": [], "Ireland": [], "Israel": [], "Italy": [], "Jamaica": [], "Japan": [],
    "Jordan": [], "Kazakhstan": [], "Kenya": [], "Kiribati": [], "Kosovo": [], "Kuwait": [],
    "Kyrgyzstan": ["Kyrgyz Republic"], "Laos": ["Lao PDR", "Lao People's Democratic Republic"],
    "Lebanon": [], "Lesotho": [], "Liberia": [], "Libya": [], "Madagascar": [], "Malawi": [],
    "Malaysia": [], "Maldives": [], "Mali": [], "Mauritania": [], "Mauritius": [],
    "Mexico": [], "Micronesia": [], "Moldova": [], "Mongolia": [], "Montenegro": [],
    "Morocco": [], "Mozambique": [], "Myanmar": ["Burma"], "Namibia": [], "Nepal": [],
    "Netherlands": [], "New Zealand": [], "Nicaragua": [], "Niger": [], "Nigeria": [],
    "North Korea": ["DPRK"], "North Macedonia": ["Macedonia"], "Norway": [], "Oman": [],
    "Pakistan": [], "Palestine": ["Gaza", "West Bank", "Palestinian territories"],
    "Panama": [], "Papua New Guinea": [], "Paraguay": [], "Peru": [], "Philippines": [],
    "Poland": [], "Portugal": [], "Qatar": [], "Romania": [], "Russia": ["Russian Federation"],
    "Rwanda": [], "Samoa": [], "Sao Tome and Principe": ["São Tomé and Príncipe"],
    "Saudi Arabia": [], "Senegal": [], "Serbia": [], "Sierra Leone": [], "Singapore": [],
    "Solomon Islands": [], "Somalia": [], "Somaliland": [], "South Africa": [],
    "South Korea": ["Republic of Korea", "Korea"], "South Sudan": [], "Spain": [],
    "Sri Lanka": [], "Sudan": [], "Suriname": [], "Sweden": [], "Switzerland": [],
    "Syria": ["Syrian Arab Republic"], "Taiwan": [], "Tajikistan": [],
    "Tanzania": ["United Republic of Tanzania", "Zanzibar"], "Thailand": [],
    "Timor-Leste": ["East Timor"], "Togo": [], "Tonga": [], "Tunisia": [],
    "Turkey": ["Türkiye", "Turkiye"], "Turkmenistan": [], "Tuvalu": [], "Uganda": [],
    "Ukraine": [], "United Arab Emirates": ["UAE"], "United Kingdom": ["UK", "England", "Scotland", "Wales"],
    "United States": ["USA", "U.S.", "United States of America"], "Uruguay": [],
    "Uzbekistan": [], "Vanuatu": [], "Venezuela": [], "Vietnam": ["Viet Nam"],
    "Yemen": [], "Zambia": [], "Zimbabwe": [],
}

_ALIASES = sorted(((a, c) for c, al in COUNTRIES.items() for a in [c, *al]),
                  key=lambda x: -len(x[0]))          # longest first: "South Sudan" before "Sudan"
_COUNTRY_RE = re.compile("|".join(r"(?<![\w-])" + re.escape(a) + r"(?![\w-])" for a, _ in _ALIASES),
                         re.I)
_ALIAS_TO = {a.lower(): c for a, c in _ALIASES}
UNCERTAIN_RE = re.compile(r"likely|inferr|assum|presum|probabl|not explicit|not stated|"
                          r"based on (?:author )?affiliation|uncertain|unclear|unknown|"
                          r"not specified|possibly|suspected|\?", re.I)


def decode_screening_countries(raw):
    """The Filter-B screening export joined a *string* with '; ', so each character became
    an item ("T; h; a; i; l; a; n; d"). Undo that losslessly; leave normal strings alone."""
    if not raw:
        return ""
    parts = raw.split("; ")
    if len(parts) > 1 and all(len(p) <= 1 for p in parts):
        return "".join(parts)
    return raw


def countries_from(raw):
    """-> (sorted canonical countries, uncertain flag, decoded free text)."""
    text = decode_screening_countries(raw)
    found = {_ALIAS_TO[m.group(0).lower()] for m in _COUNTRY_RE.finditer(text)}
    return sorted(found), bool(UNCERTAIN_RE.search(text)) or not found, text


# Medical domains: keyword rules over title, description, population and variables.
DOMAINS = {
    "HIV/AIDS": r"\bhiv\b|\baids\b|antiretroviral|\bart\b(?= (?:clinic|adherence|initiation))|\bplhiv\b|\bprep\b",
    "Tuberculosis": r"tubercul|\btb\b|mycobacter",
    "Malaria": r"malaria|plasmodium|anophel",
    "COVID-19": r"covid|sars-cov-2|coronavirus disease 2019|pandemic",
    "Other infectious diseases": r"hepatitis|\bhbv\b|\bhcv\b|dengue|cholera|typhoid|measles|influenza|"
                                 r"diarrh|pneumonia|sepsis|infection|antimicrobial|antibiotic|"
                                 r"helminth|schistosom|leishmani|trypanosom|chagas|filaria|zika|"
                                 r"chikungunya|ebola|rabies|leprosy|neglected tropical|\bhpv\b|"
                                 r"syphilis|sexually transmitted|vaccin|immuni[sz]ation",
    "Maternal & reproductive health": r"pregnan|maternal|antenatal|prenatal|postnatal|postpartum|"
                                      r"childbirth|delivery care|obstetric|contracepti|family planning|"
                                      r"abortion|fertility|infertil|menstrua|midwi|reproductive",
    "Child & neonatal health": r"neonat|newborn|infant|child(?!birth)|paediatric|pediatric|adolescen|"
                               r"school-?age|under-?five|stunting|wasting",
    "Mental health": r"mental|depress|anxiety|psychiatr|psycholog|suicid|schizophren|bipolar|"
                     r"ptsd|post-traumatic|wellbeing|well-being|burnout|stress\b",
    "Substance use": r"alcohol|tobacco|smok|cigarette|substance use|drug use|opioid|cannabis|khat",
    "Cardiovascular & metabolic": r"cardiovasc|hypertens|blood pressure|stroke|heart|coronary|"
                                  r"diabet|glyc|insulin|obes|overweight|metabolic syndrome|"
                                  r"cholesterol|lipid",
    "Cancer": r"cancer|tumou?r|oncolog|carcinom|neoplas|leukemi|lymphoma|malignan",
    "Nutrition": r"nutrition|malnutrition|undernutrition|diet|food|micronutrient|anaemi|anemi|"
                 r"vitamin|breastfeed|feeding",
    "Respiratory": r"asthma|copd|respiratory|lung|pulmonary",
    "Kidney": r"kidney|renal|dialysis|nephro",
    "Neurology": r"neurolog|epilep|dementia|alzheimer|parkinson|cognit|brain|headache|migraine",
    "Injury & violence": r"injur|trauma\b|violence|accident|burn\b|road traffic|fracture|abuse",
    "Oral & eye health": r"dental|oral health|caries|periodont|tooth|teeth|eye|visual|vision|"
                         r"ophthalm|glaucoma|cataract|refractive",
    "Musculoskeletal": r"musculoskeletal|back pain|arthritis|osteo|rheumat",
    "Health systems & services": r"health systems?\b|health services?\b|health ?care workers?|health workers?|"
                                r"nurses?\b|service utili[sz]ation|utili[sz]ation of|health insurance|"
                                r"out-of-pocket|catastrophic (?:health )?expenditure|quality of care|"
                                r"primary (?:health )?care|telemedicine|telehealth|digital health|"
                                r"health facilit|referral|patient satisfaction",
}
_DOMAIN_RE = {k: re.compile(v, re.I) for k, v in DOMAINS.items()}


def domains_from(text):
    out = [k for k, r in _DOMAIN_RE.items() if r.search(text)]
    return out or ["Unclassified"]


ORG_RE = re.compile(r"universit|institut|hospital|college|ministry|cent(?:re|er)\b|school|council|"
                    r"foundation|academy|agency|organi[sz]ation|facult|laborator|clinic|trust\b|"
                    r"programme|program\b|society|department of health|research unit|"
                    r"\bNGO\b|médecins|unicef|\bwho\b", re.I)


def organisation_from(affiliation):
    """Most institution-like segment of the first affiliation ("Mahidol University")."""
    if not affiliation:
        return None
    first = affiliation.split(";")[0]
    first = re.sub(r"\b\d{4} \d{4} \d{4} \d{3}[\dX](?!\d)|grid\.\d+\.[0-9a-f]+|https?://\S+", " ", first)
    segs = [s.strip(" .") for s in first.split(",") if s.strip(" .")]
    sub = re.compile(r"^(?:the )?(?:dep(?:artmen)?t|division|unit|section|laborator|faculty|school|"
                     r"college|programme|program|centre|center|institute) (?:of|for)\b", re.I)
    strong = re.compile(r"universit|hospital|ministry|institut|council|foundation|agency|"
                        r"organi[sz]ation|academy|trust\b|\bNGO\b", re.I)
    for test in (lambda x: strong.search(x) and not sub.match(x),
                 lambda x: ORG_RE.search(x) and not sub.match(x),
                 lambda x: ORG_RE.search(x)):
        for s in segs:
            if test(s):
                return s[:160]
    return segs[0][:160] if segs else None
