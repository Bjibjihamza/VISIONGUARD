"""Create the synthetic VisionGuard registry.

Plates were read manually from the Moroccan test-image crops, not from OCR output:
the first 12 from the original MLPDR samples, the others from data/plates/test/images/
(only plates legible without doubt; blurred, cropped or non-standard plates are excluded). Owners, addresses and vehicle attributes are entirely fictitious.

    python database/seed.py [--reset]
"""
import argparse
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.registry import DB_PATH, normalize_plate  # noqa: E402

SCHEMA = Path(__file__).resolve().parent / "schema.sql"

# (plate as printed, brand, model, color, year, category, fuel)
VEHICLES = [
    ("51799 | أ | 56", "Dacia", "Logan", "Blanc", 2016, "Véhicule particulier", "Diesel"),    # 20200614_205457
    ("15181 | د | 8", "Renault", "Clio", "Bleu", 2018, "Véhicule particulier", "Essence"),    # 20200615_191021(0)
    ("4342 | ب | 72", "Peugeot", "208", "Gris", 2019, "Véhicule particulier", "Diesel"),      # 20200615_191144
    ("55474 | أ | 48", "Toyota", "Yaris", "Noir", 2017, "Véhicule particulier", "Hybride"),   # 20200615_191250
    ("76855 | ه | 6", "Hyundai", "Accent", "Argent", 2015, "Véhicule particulier", "Diesel"), # 20200616_174637
    ("9140 | د | 8", "Fiat", "Doblo", "Blanc", 2014, "Utilitaire léger", "Diesel"),           # 20200616_174655
    ("55448 | ه | 6", "Volkswagen", "Golf", "Gris", 2020, "Véhicule particulier", "Essence"), # 20200617_184900
    ("54671 | أ | 13", "Dacia", "Duster", "Rouge", 2021, "Véhicule particulier", "Diesel"),   # 20200617_185111
    ("68628 | و | 6", "Kia", "Picanto", "Rouge", 2016, "Véhicule particulier", "Essence"),    # 20200617_185129
    ("31838 | أ | 11", "Citroën", "Berlingo", "Blanc", 2013, "Utilitaire léger", "Diesel"),   # 20200617_185151
    ("16038 | أ | 11", "Ford", "Fiesta", "Bleu", 2012, "Véhicule particulier", "Essence"),    # 20200617_185223
    ("87000 | أ | 1", "Mercedes-Benz", "Classe C", "Noir", 2019, "Véhicule particulier", "Diesel"),  # 20200617_185301
]

# Plates read from data/plates/test/images/ (file prefix in comment).
NEW_PLATES = [
    "74535 | أ | 26",  # 28138008
    "39304 | أ | 56",  # 28139190
    "32918 | د | 26",  # 28139244
    "50149 | د | 26",  # 28139586
    "52960 | أ | 72",  # 28161463
    "16653 | ب | 1",   # 28185229
    "36170 | د | 26",  # 28200584
    "46982 | ب | 7",   # 28289580
    "34888 | ط | 6",   # 28294781
    "47346 | ب | 33",  # 28380303
    "82025 | أ | 15",  # 28403500
    "41284 | د | 26",  # 28485741
    "43272 | د | 26",  # 28536527
    "14670 | ب | 40",  # 28552503
    "44634 | د | 8",   # 28552578
    "98451 | و | 1",   # 28640570
    "25466 | ط | 1",   # 28672599
    "48039 | و | 1",   # 28733754
    "77736 | أ | 44",  # 28763649
    "44476 | أ | 14",  # 28788670
    "28813 | ب | 8",   # 29092293
    "68452 | أ | 55",  # 29095503
    "8365 | أ | 20",   # marokko2
    "6290 | أ | 44",   # unnamed
]
_MODELS = [("Dacia", "Sandero"), ("Renault", "Mégane"), ("Peugeot", "301"), ("Toyota", "Corolla"),
           ("Hyundai", "i10"), ("Volkswagen", "Polo"), ("Skoda", "Octavia"), ("Kia", "Rio"),
           ("Fiat", "Tipo"), ("Citroën", "C3"), ("Ford", "Focus")]
_COLORS = ["Blanc", "Gris", "Noir", "Bleu", "Argent", "Rouge"]
_FUELS = ["Diesel", "Essence", "Diesel", "Hybride"]
for _i, _plate in enumerate(NEW_PLATES):
    _brand, _model = _MODELS[_i % len(_MODELS)]
    VEHICLES.append((_plate, _brand, _model, _COLORS[_i % len(_COLORS)], 2010 + (_i * 3) % 14,
                     "Utilitaire léger" if _i % 9 == 4 else "Véhicule particulier", _FUELS[_i % len(_FUELS)]))

# (first name, last name, city) — fictitious combinations.
OWNERS = [
    ("Yasmine", "Bennani", "Rabat"), ("Karim", "El Idrissi", "Casablanca"),
    ("Salma", "Tazi", "Fès"), ("Omar", "Alaoui", "Marrakech"),
    ("Nadia", "Berrada", "Tanger"), ("Youssef", "Chraibi", "Meknès"),
    ("Imane", "Lahlou", "Agadir"), ("Mehdi", "Benjelloun", "Oujda"),
    ("Sara", "Fassi", "Kénitra"), ("Hamid", "Ouazzani", "Tétouan"),
    ("Leila", "Sqalli", "El Jadida"), ("Rachid", "Amrani", "Rabat"),
]
_FIRST = ["Amina", "Hicham", "Zineb", "Anas", "Kenza", "Reda", "Houda", "Ilyas", "Meryem", "Soufiane",
          "Ghita", "Adil", "Rim", "Bilal", "Hajar", "Tarik", "Asmae", "Nabil", "Loubna", "Walid"]
_LAST = ["Kettani", "Bouzidi", "Naciri", "Rami", "Belhaj", "Sebti", "Mansouri", "Haddad", "Ziani",
         "Cherkaoui", "Filali", "Raissouni", "Lamrani", "Sbai", "Bakkali"]
_CITIES = ["Casablanca", "Rabat", "Fès", "Marrakech", "Tanger", "Agadir", "Meknès", "Oujda", "Salé", "Nador"]
while len(OWNERS) < len(VEHICLES):
    _k = len(OWNERS)
    OWNERS.append((_FIRST[_k % len(_FIRST)], _LAST[(_k * 7) % len(_LAST)], _CITIES[_k % len(_CITIES)]))


def seed(path=DB_PATH, reset=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if reset and path.exists():
        path.unlink()
    db = sqlite3.connect(str(path))
    try:
        db.executescript(SCHEMA.read_text(encoding="utf-8"))
        for i, (first, last, city) in enumerate(OWNERS, start=1):
            db.execute(
                "INSERT OR IGNORE INTO owners (id, owner_ref, first_name, last_name, city, address) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (i, "PRP-{:04d}".format(i), first, last, city,
                 "{} rue Fictive, {}".format(10 + i * 7, city)))
        for i, (plate, brand, model, color, year, category, fuel) in enumerate(VEHICLES, start=1):
            normalized, _ = normalize_plate(plate)
            if normalized is None:
                raise ValueError("Invalid seed plate: " + plate)
            db.execute(
                "INSERT OR IGNORE INTO vehicles (normalized_plate, brand, model, color, year, "
                "category, fuel, owner_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (normalized, brand, model, color, year, category, fuel, i))
        db.commit()
    finally:
        db.close()
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reset", action="store_true", help="recreate the database")
    out = seed(reset=parser.parse_args().reset)
    print("Registry ready:", out)
