"""Shared pieces of the CRNN reader: charset, two-line handling, input preprocessing.

Pure numpy/OpenCV so the same functions run in the training env (Python 3.11) and in the app
env (Python 3.8). Used by training/*.py and backend/inference/crnn_ocr.py.
"""
import cv2
import numpy as np

DIGITS = "0123456789"
LETTERS = "أبدهوط"          # ش deliberately unsupported (no training sample)
CHARSET = DIGITS + LETTERS   # CTC index 0 = blank, index i+1 = CHARSET[i]
INPUT_H, INPUT_W = 64, 256
TWO_LINE_MAX_ASPECT = 2.0    # crops this narrow (w/h) may be two-line plates: both layouts are read

# Aspect ratio alone does not separate the layouts (stretched source images: one-line crops go
# down to ~1.2, two-line ones up to ~1.9), so the training layout is annotated in two_line.txt and,
# at inference, a narrow crop is read both ways and the model's own score picks the layout.


def to_single_line(img):
    """Two-line plate (top: letter|region, bottom: serial) -> one line: bottom then top,
    which is the physical reading order serial, letter, region of a one-line plate."""
    mid = img.shape[0] // 2
    top, bottom = img[:mid], img[mid:mid * 2]
    return np.hstack([bottom, top])


def layout_variants(img):
    """[(layout, image)] to read: always the crop as is, plus its split version if it is narrow."""
    h, w = img.shape[:2]
    variants = [(1, img)]
    if w / float(max(h, 1)) < TWO_LINE_MAX_ASPECT and h >= 16:
        variants.append((2, to_single_line(img)))
    return variants


def preprocess(img):
    """BGR one-line image -> float32 array (3, INPUT_H, INPUT_W), normalized with ImageNet stats.

    The crop is stretched to the full input instead of padded: the source images were resized
    without keeping their aspect (one-line plate crops have w/h from ~1.2 to ~5), so the crop
    aspect carries no information and padding would squeeze narrow crops into a few CTC frames.
    """
    resized = cv2.resize(img, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA
                         if img.shape[1] > INPUT_W else cv2.INTER_CUBIC)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    rgb = (rgb - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


def ctc_decode(probs):
    """Greedy CTC decoding of probs (T, C) (softmax output).

    Returns a list of (char, prob, t_start, t_end): prob is the highest softmax probability of
    that character over its run of frames (a real model output, not a derived score).
    """
    best = probs.argmax(axis=1)
    out, t, T = [], 0, len(best)
    while t < T:
        k = int(best[t])
        start = t
        while t + 1 < T and int(best[t + 1]) == k:
            t += 1
        if k != 0:  # each maximal run of a non-blank class is one character
            out.append((CHARSET[k - 1], float(probs[start:t + 1, k].max()), start, t))
        t += 1
    return out


def target_from_final(final):
    """'51799|أ|56' -> '51799أ56' (physical left-to-right order, no separators)."""
    parts = [p.strip() for p in final.split("|")]
    if len(parts) != 3:
        return None
    s = "".join(parts)
    return s if s and all(c in CHARSET for c in s) else None


PLATE_RE = None


def plate_parts(text):
    """'51799أ56' -> ('51799', 'أ', '56') when it has the plate structure, else None."""
    global PLATE_RE
    if PLATE_RE is None:
        import re
        PLATE_RE = re.compile(r"([0-9]{1,5})([" + LETTERS + r"])([0-9]{1,2})")
    m = PLATE_RE.fullmatch(text)
    return m.groups() if m else None


def read_crop(run, img):
    """Read a plate crop with a network callable run(batch (N,3,H,W)) -> probs (N,T,C).

    Every layout variant is decoded; the reading kept is the one with the plate structure
    (if any variant has it), then the highest mean character probability. Returns a dict:
    text, chars [(char, prob, t0, t1)], layout, frames (T), and all variants' readings.
    """
    variants = layout_variants(img)
    probs = run(np.stack([preprocess(v) for _, v in variants]))
    readings = []
    for (layout, _), p in zip(variants, probs):
        chars = ctc_decode(p)
        text = "".join(c for c, _, _, _ in chars)
        score = float(np.mean([q for _, q, _, _ in chars])) if chars else 0.0
        readings.append({"layout": layout, "text": text, "chars": chars, "score": score,
                         "valid": plate_parts(text) is not None, "frames": p.shape[0]})
    best = max(readings, key=lambda r: (r["valid"], r["score"]))
    return dict(best, variants=readings)
