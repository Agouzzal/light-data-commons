"""Heuristic cue detectors (analysis only, approximate). One entry per line = one phrase.

Imported by ea2.py; no input or output of its own (see README.md in this folder).
"""
import re
def _phrases(block): return [l.strip() for l in block.strip().splitlines() if l.strip()]
LMIC = _phrases("""
Afghanistan
Bangladesh
Benin
Bhutan
Bolivia
Burkina Faso
Burundi
Cambodia
Cameroon
Central African Republic
Chad
Comoros
Congo
Côte d'Ivoire
Ivory Coast
Djibouti
Egypt
Eritrea
Eswatini
Swaziland
Ethiopia
Gambia
Ghana
Guinea
Haiti
Honduras
India
Indonesia
Iran
Kenya
Kiribati
Kyrgyzstan
Lao
Laos
Lebanon
Lesotho
Liberia
Madagascar
Malawi
Mali
Mauritania
Morocco
Mozambique
Myanmar
Nepal
Nicaragua
Niger
Nigeria
Pakistan
Papua New Guinea
Philippines
Rwanda
Senegal
Sierra Leone
Somalia
Sudan
Sri Lanka
Syria
Tajikistan
Tanzania
Timor-Leste
Togo
Tunisia
Uganda
Ukraine
Uzbekistan
Vanuatu
Vietnam
Viet Nam
Yemen
Zambia
Zimbabwe
Albania
Algeria
Argentina
Armenia
Azerbaijan
Belarus
Belize
Bosnia
Botswana
Brazil
China
Colombia
Costa Rica
Cuba
Dominican Republic
Ecuador
El Salvador
Fiji
Gabon
Guatemala
Iraq
Jamaica
Kazakhstan
Kosovo
Libya
Malaysia
Maldives
Mauritius
Mexico
Moldova
Mongolia
Montenegro
Namibia
North Macedonia
Paraguay
Peru
Serbia
South Africa
Suriname
Thailand
Turkey
Türkiye
Turkmenistan
Venezuela
Samoa
Tonga
Palestine
Gaza
West Bank
Angola
Cabo Verde
Cape Verde
Indian
Chinese
Brazilian
Nigerian
Kenyan
Ethiopian
Ugandan
Ghanaian
Pakistani
Bangladeshi
Egyptian
Iranian
Mexican
Colombian
Peruvian
Vietnamese
Indonesian
Thai
Malaysian
Nepalese
Nepali
Tanzanian
Malawian
Zambian
Rwandan
Cameroonian
Sudanese
Turkish
Moroccan
Tunisian
Sri Lankan
Filipino
Haitian
Senegalese
Mozambican
Zimbabwean
Afghan
Iraqi
Syrian
Lebanese
Dhaka
Nairobi
Kampala
Lagos
Ibadan
Kano
Abuja
Addis Ababa
Delhi
Mumbai
Chennai
Kolkata
Bangalore
Bengaluru
Hyderabad
Pune
Karachi
Lahore
Islamabad
Peshawar
Beijing
Shanghai
Guangzhou
Wuhan
Shenzhen
Chengdu
Chongqing
Hangzhou
Nanjing
Xinjiang
Sichuan
Guangdong
Henan
Hunan
Hubei
Yunnan
Zhejiang
Jiangsu
Shandong
Tehran
Shiraz
Isfahan
Mashhad
Tabriz
Cairo
Kinshasa
Accra
Kumasi
Dar es Salaam
Lusaka
Lilongwe
Blantyre
Harare
Kigali
Maputo
Yaoundé
Dakar
Kathmandu
Hanoi
Jakarta
Manila
Bangkok
Lima
Bogotá
Bogota
Medellín
Medellin
Quito
São Paulo
Sao Paulo
Rio de Janeiro
Recife
Bahia
Karnataka
Kerala
Tamil Nadu
Gujarat
Maharashtra
Bihar
Uttar Pradesh
Odisha
Rajasthan
Rajkot
sub-Saharan
low- and middle-income
low and middle income
low-income
LMIC
LMICs
resource-limited
resource-poor
developing countries
developing country
""")
HIC = _phrases("""
United States
USA
America
American
United Kingdom
UK
England
Scotland
Wales
British
Canada
Canadian
Australia
Australian
Germany
German
France
French
Italy
Italian
Spain
Spanish
Netherlands
Dutch
Sweden
Swedish
Norway
Norwegian
Denmark
Danish
Finland
Finnish
Japan
Japanese
Korea
Korean
Taiwan
Singapore
Israel
Switzerland
Swiss
Austria
Belgium
Ireland
New Zealand
Saudi
Qatar
Emirates
Kuwait
Hong Kong
Portugal
Greece
Poland
Czech
Chile
Uruguay
Europe
European
""")
def _alt(words):
    return r"\b(?:" + "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True)) + r")\b"
# "African" alone counts (Africa is mostly LMIC) except "African American"
LMIC_RE = re.compile(_alt(LMIC) + r"|\bAfrican?\b(?![ -]American)")
HIC_RE = re.compile(_alt(HIC) + r"|\bU\.S\.")
PUBLIC_DB_RE = re.compile(r"\b(?:TCGA|Cancer Genome Atlas|GEO|GSE\d+|Gene Expression Omnibus|ArrayExpress|UK Biobank|Biobank|Demographic and Health Surveys?|DHS|NHANES|MIMIC|SEER|Global Burden of Disease|GBD|DrugBank|ICGC|cBioPortal|TCIA|Kaggle|MICS|databases?|public(?:ly)? available|open[- ]access data|data repository|registry|registries|GWAS)\b", re.I)
SECONDARY_RE = re.compile(r"\b(?:secondary (?:data )?analysis|surveillance data|routine(?:ly collected)? data|routinely collected|national surveys?|nationally representative|health information system|DHIS2?|data (?:were|was) (?:obtained|extracted|retrieved) from|retrospective(?:ly)? (?:analy[sz]ed|review)|records? review)\b", re.I)
NEWDATA_RE = re.compile(r"\b(?:we recruited|were recruited|recruited|enrolled|enrolment|enrollment|cross-sectional|prospective(?:ly)?|cohort study|case-control|randomi[sz]ed|questionnaires?|interview(?:s|ed)?|focus group|households?|participants|samples were collected|were collected|we collected|patients attending|community-based|hospital-based|survey was conducted)\b", re.I)
NONHUMAN_RE = re.compile(r"\b(?:mice|mouse|murine|rats?|rodents?|mosquito(?:es)?|Aedes|Anopheles|Culex|larva[el]?|vectors?|cattle|livestock|poultry|chickens?|pigs?|goats?|sheep|dogs?|plants?|soil|crops?|in vitro|cell lines?|zebrafish|wastewater|water samples)\b", re.I)
REVIEW_RE = re.compile(r"\b(?:systematic review|meta-analys[ie]s|scoping review|narrative review|literature review|bibliometric|in silico|molecular docking|machine learning model|deep learning)\b", re.I)
CUES = {"lmic": LMIC_RE, "hic": HIC_RE, "public_db": PUBLIC_DB_RE, "secondary": SECONDARY_RE,
        "new_data": NEWDATA_RE, "nonhuman": NONHUMAN_RE, "review_comp": REVIEW_RE}
