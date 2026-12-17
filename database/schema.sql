-- VisionGuard demonstration registry. Every record is synthetic.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS owners (
    id            INTEGER PRIMARY KEY,
    owner_ref     TEXT NOT NULL UNIQUE,
    first_name    TEXT NOT NULL,
    last_name     TEXT NOT NULL,
    city          TEXT NOT NULL,
    address       TEXT NOT NULL,
    is_synthetic  INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic = 1)
);

CREATE TABLE IF NOT EXISTS vehicles (
    id                 INTEGER PRIMARY KEY,
    normalized_plate   TEXT NOT NULL UNIQUE,   -- e.g. 51799أ56 (serial, letter, region)
    brand              TEXT NOT NULL,
    model              TEXT NOT NULL,
    color              TEXT NOT NULL,
    year               INTEGER NOT NULL,
    category           TEXT NOT NULL,
    fuel               TEXT NOT NULL,
    owner_id           INTEGER NOT NULL REFERENCES owners(id),
    is_synthetic       INTEGER NOT NULL DEFAULT 1 CHECK (is_synthetic = 1)
);
