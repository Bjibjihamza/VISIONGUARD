"""Merge plate text labels with deterministic rules.

    python scripts/merge_labels.py

Sources: pass 1 (plate_text.csv), pass 2 (relabel_ids.csv, text_2) and the YOLOv3 reading
(label_check.csv). Rules, in order:
  - re-read in pass 2: the pass-2 text (validated on a random sample) is accepted when it is
    complete and in the standard format; uncertain or unreadable pass-2 plates are excluded;
  - not re-read: the pass-1 text is accepted when complete (its letter already agrees with the
    YOLOv3 reading); special plates are excluded.
Nothing is guessed. Writes data/plates/plate_text_final.csv with a status per plate
(accepted / excluded / review) and every source kept for traceability.
"""
import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLATES = ROOT / "data" / "plates"
STANDARD = re.compile(r"^([0-9?]{1,5})\|([أبدهوط?])\|([0-9?]{1,2})$")


def parts(text):
    m = STANDARD.match(text or "")
    return m.groups() if m else None


def model_parts(text):
    p = [x.strip() for x in (text or "").split("|")]
    return (p[0], p[1], p[2]) if len(p) == 3 else (re.sub(r"\D", "", text or ""), "", "")


def vote(values):
    counts = Counter(v for v in values if v and "?" not in v)
    if not counts:
        return None
    value, n = counts.most_common(1)[0]
    return value if n >= 2 else None


def read_csv(name):
    return {r["id"]: r for r in csv.DictReader((PLATES / name).open(encoding="utf-8-sig"))}


def main():
    pass1 = read_csv("plate_text.csv")
    pass2 = read_csv("relabel_ids.csv")
    model = read_csv("label_check.csv")
    out, stats = [], Counter()
    for pid, row in pass1.items():
        t1 = row["text"].strip()
        t2 = pass2[pid]["text_2"].strip() if pid in pass2 else None
        tm = model[pid]["model"]
        p1, p2, pm = parts(t1), parts(t2), model_parts(tm)

        if t2 is None:
            # Not re-read: pass 1 already agrees with the model on the letter (or is special).
            if p1 and "?" not in t1:
                status, final, note = "accepted", t1, "pass1 + model letter"
            elif t1.startswith("SPECIAL:"):
                status, final, note = "excluded", "", "special"
            else:
                status, final, note = "review", "", "partial pass 1"
        elif p2 and "?" not in t2:
            # Pass 2 (careful re-read, validated on a random sample) is authoritative.
            status, final, note = "accepted", t2, "pass2"
        else:
            # Uncertain or unreadable in pass 2: dropped, never guessed.
            status, final, note = "excluded", "", "pass2 uncertain or unreadable"
        stats[status] += 1
        out.append({"id": pid, "crop": row["crop"], "split": row["split"], "final": final,
                    "status": status, "note": note, "pass1": t1, "pass2": t2 or "", "model": tm})

    with (PLATES / "plate_text_final.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    letters = Counter(r["final"].split("|")[1] for r in out if r["status"] == "accepted")
    print("status:", dict(stats))
    print("accepted letters:", dict(letters))
    print("accepted by split:", dict(Counter(r["split"] for r in out if r["status"] == "accepted")))


if __name__ == "__main__":
    main()
