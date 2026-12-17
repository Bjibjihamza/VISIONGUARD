"""Plate normalization and exact lookup in the local SQLite vehicle registry."""
import re
import sqlite3
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "database" / "vehicles.sqlite3"

# Arabic letters used on Moroccan plates and readable by at least one OCR engine
# ش is not supported (no training examples); the old YOLOv3 model can still emit it, which
# then makes the reading invalid instead of matching a wrong record.
PLATE_LETTERS = "أبودهط"
# A bare alef is the same plate letter as alef-with-hamza (OCR models emit either form).
LETTER_VARIANTS = {"ا": "أ"}
PLATE_PATTERN = re.compile(r"([0-9]{1,5})([" + PLATE_LETTERS + r"])([0-9]{1,2})")


def normalize_plate(value):
    """Return (normalized, segments) for a Moroccan plate, or (None, None).

    Only canonical Unicode forms, digit scripts and separators are normalized;
    missing or extra characters are never guessed.
    """
    if not isinstance(value, str):
        return None, None
    value = unicodedata.normalize("NFKC", value)
    value = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in value)
    value = re.sub(r"[\s|\-]", "", value)
    value = "".join(LETTER_VARIANTS.get(c, c) for c in value)
    match = PLATE_PATTERN.fullmatch(value)
    if match is None:
        return None, None
    serial, letter, region = match.groups()
    return value, {"serial": serial, "letter": letter, "region": region}


def _connect(path):
    db = sqlite3.connect("file:{}?mode=ro".format(Path(path).as_posix()), uri=True)
    db.row_factory = sqlite3.Row
    return db


def lookup(normalized, path=DB_PATH):
    """Exact match on the normalized plate. Returns the record or None."""
    db = _connect(path)
    try:
        row = db.execute(
            """SELECT v.normalized_plate, v.brand, v.model, v.color, v.year, v.category, v.fuel,
                      o.owner_ref, o.first_name, o.last_name, o.city, o.address
               FROM vehicles v JOIN owners o ON o.id = v.owner_id
               WHERE v.normalized_plate = ?""",
            (normalized,),
        ).fetchone()
    finally:
        db.close()
    if row is None:
        return None
    return {
        "vehicle": {k: row[k] for k in ("normalized_plate", "brand", "model", "color",
                                        "year", "category", "fuel")},
        "owner": {k: row[k] for k in ("owner_ref", "first_name", "last_name", "city", "address")},
        "synthetic": True,
    }


def record_count(path=DB_PATH):
    db = _connect(path)
    try:
        return db.execute("SELECT COUNT(*) FROM vehicles").fetchone()[0]
    finally:
        db.close()
