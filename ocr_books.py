#!/usr/bin/env python3
"""
ocr_books.py — Build a book-metadata CSV from photographs of book covers.
(qwen4 version: vision via the local Ollama `qwen4:latest` model.)

Pipeline
  1. Source images: download a public Google Drive folder (via gdown) or read a
     local directory.
  2. For each photo, ask a vision model (default: local Ollama `qwen4:latest`,
     OpenAI-compatible endpoint) to enumerate every book in the photo and read
     each book's title + author. qwen4 is a reasoning model: it spends tokens
     on reasoning before emitting content, so --max-tokens defaults high (16000;
     at 8000 a dense multi-book photo intermittently returns nothing).
  3. Enrich each book with the Google Books API (ISBN + overview). Supply a free
     API key via --api-key, the GOOGLE_BOOKS_API_KEY env var, or a .env file
     (looked up in the cwd, then its parent) for reliable results (keyless calls
     are rate-limited / 429).
  4. Append one CSV row per book to the output CSV (default: books_shirky.csv),
     guarded against duplicates so re-runs do not create repeated rows.

Output columns
  title, author, isbn, amazon_link, kindle_edition, chapter_list, overview,
  source_image, confidence (high/medium/low), needs_review (Y/N), review_reason

Notes / limits
  * A single *photo* often contains several books; the vision model enumerates
    them, one CSV row per book. `source_image` records which photo each row came
    from.
  * `kindle_edition` and `chapter_list` default to "N/A": Amazon blocks this
    host and there is no free, reliable public source for these two fields.
    Pass --try-amazon for a best-effort attempt.
  * `amazon_link` is a deterministic Amazon *search* URL (ISBN-based when known),
    not a canonical per-product ASIN link.

Requires: Pillow, gdown, requests (pip); a reachable vision endpoint (Ollama by
default); internet access for Google Books enrichment.
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import io
import json
import os
import re
import sys
import time
import urllib.parse
from typing import Optional

from PIL import Image, ImageOps

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(f"[ocr_books] {msg}", file=sys.stderr, flush=True)

# --------------------------------------------------------------------------- #
# Image sourcing
# --------------------------------------------------------------------------- #
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"}


def find_images(dirpath: str) -> list[str]:
    out: list[str] = []
    for root, _dirs, files in os.walk(dirpath):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in IMG_EXT:
                out.append(os.path.join(root, f))
    return out


def download_drive(url_or_id: str, dest_dir: str) -> list[str]:
    """Download a public Drive folder. Returns the list of downloaded files."""
    import gdown
    os.makedirs(dest_dir, exist_ok=True)
    url = url_or_id if url_or_id.startswith("http") else (
        f"https://drive.google.com/drive/folders/{url_or_id}"
    )
    log(f"Downloading Drive folder -> {dest_dir}")
    paths = gdown.download_folder(url=url, output=dest_dir, quiet=False)
    return paths or find_images(dest_dir)


def collect_images(args: argparse.Namespace) -> list[str]:
    if args.local_dir:
        images = find_images(args.local_dir)
        if not images:
            raise SystemExit(f"No image files found in --local-dir {args.local_dir!r}")
        return images
    if args.drive:
        images = download_drive(args.drive, args.download_dir)
        if not images:
            raise SystemExit("Download from Drive produced no images.")
        return images
    raise SystemExit("Nothing to do: provide a Drive folder URL/id or --local-dir.")


# --------------------------------------------------------------------------- #
# Vision OCR (OpenAI-compatible endpoint, e.g. Ollama)
# --------------------------------------------------------------------------- #
VISION_PROMPT = (
    "You are an expert at reading book covers in photographs. This photo may contain "
    "ONE or MORE books (front covers and/or spines). Identify every DISTINCT book you "
    "can see. For each book provide:\n"
    "  - title: the exact book title as printed (include a clearly printed subtitle)\n"
    "  - author: the author name(s) as printed; use \"\" if none is visible\n"
    "Only include books you are reasonably confident about. Do NOT invent books and do "
    "not list the same book twice. If the photo is a single cover, return exactly one "
    "object.\n"
    'Respond with ONLY a valid JSON array of objects, e.g. '
    '[{"title":"...","author":"..."}]. No markdown, no commentary, no trailing commas.'
)


def downscale_b64(path: str, maxside: int) -> str:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    im.thumbnail((maxside, maxside))
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def vision_books(
    path: str,
    base: str,
    model: str,
    key: str,
    max_tokens: int,
    timeout: int,
    maxside: int = 1152,
) -> str:
    """Return the raw text content from the vision model for one image."""
    import requests

    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VISION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{downscale_b64(path, maxside)}"},
                    },
                ],
            }
        ],
    }
    r = requests.post(f"{base.rstrip('/')}/chat/completions", headers=headers, json=body, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"vision HTTP {r.status_code}: {r.text[:300]}")
    return r.json()["choices"][0]["message"]["content"]


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))


def _normalize_books(lst) -> list[dict]:
    out: list[dict] = []
    for o in lst:
        if not isinstance(o, dict):
            continue
        t = str(o.get("title") or o.get("book_title") or "").strip()
        a = o.get("author") or o.get("authors") or ""
        if isinstance(a, list):
            a = ", ".join(str(x) for x in a)
        a = str(a).strip()
        if not t:
            continue
        out.append({"title": t, "author": a})
    # de-dup (order-preserving)
    seen: set = set()
    res: list[dict] = []
    for b in out:
        k = (b["title"].lower(), b["author"].lower())
        if k in seen:
            continue
        seen.add(k)
        res.append(b)
    return res


def parse_books_json(text: str, max_books: int) -> list[dict]:
    """Robustly parse the model output into a list of {title, author}.

    Handles markdown fences, stray prose, and truncated (incomplete) JSON by
    salvaging complete objects.
    """
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)

    candidates = [s]
    lb, rb = s.find("["), s.rfind("]")
    if lb != -1 and rb > lb:
        candidates.insert(0, s[lb : rb + 1])

    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                data = [data]
            if isinstance(data, list):
                books = _normalize_books(data)
                if books:
                    return books[:max_books]
        except Exception:
            pass

    # Salvage complete objects individually (tolerates a truncated last object).
    books: list[dict] = []
    for m in re.finditer(r"\{[^{}]*\}", s):
        try:
            books.extend(_normalize_books([json.loads(m.group(0))]))
        except Exception:
            continue
    return books[:max_books]


# --------------------------------------------------------------------------- #
# Google Books enrichment
# --------------------------------------------------------------------------- #
GB_URL = "https://www.googleapis.com/books/v1/volumes"


def _has_valid_isbn(item: dict) -> bool:
    vi = item.get("volumeInfo", {})
    for i in vi.get("industryIdentifiers", []) or []:
        v = (i.get("identifier") or i.get("value") or "").strip()
        if i.get("type") in ("ISBN_13", "ISBN_10") and re.fullmatch(r"(\d{9}[\dXx]|\d{13})", v):
            return True
    return False


def google_books_lookup(
    title: str, author: str, api_key: str, retries: int = 3, timeout: int = 25
) -> Optional[dict]:
    """Return {title, author, isbn, overview, info_link} or None.

    Tries a title+author query first, then falls back to title-only, preferring
    the record that actually has a real ISBN.
    """
    import requests

    main_title = (title.split(":")[0].strip() or title)
    queries = []
    if author:
        queries.append(f'intitle:"{main_title}" inauthor:"{author}"')
    queries.append(f'intitle:"{main_title}"')

    def fetch(q: str) -> list[dict]:
        params: dict = {"q": q, "maxResults": 8}
        if api_key:
            params["key"] = api_key
        for i in range(retries):
            try:
                r = requests.get(GB_URL, params=params, timeout=timeout)
            except Exception:
                time.sleep(1.5 ** (i + 1))
                continue
            if r.status_code == 200:
                return r.json().get("items", [])
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 ** (i + 1))
                continue
            return []  # hard 4xx: stop

    best_item: Optional[dict] = None
    for q in queries:
        items = fetch(q)
        if not items:
            continue
        with_isbn = [it for it in items if _has_valid_isbn(it)]
        cand = _best_match(with_isbn or items, title, author)
        if best_item is None:
            best_item = cand
        if _extract_book(cand).get("isbn"):
            return _extract_book(cand)  # found a real ISBN -> done

    if best_item is not None:
        return _extract_book(best_item)
    return None


def _best_match(items: list[dict], title: str, author: str) -> dict:
    qt, qa = _words(title), _words(author or "")
    best, best_score = None, float("-inf")
    for item in items:
        vi = item.get("volumeInfo", {})
        vt = _words(vi.get("title", ""))
        va = _words(", ".join(vi.get("authors", []) or []))
        sc = 0.0
        if qt:
            sc += 5.0 * len(qt & vt) / max(1, len(qt))
        if qa:
            sc += 3.0 if (qa & va) else -2.0
        if any(_idval(i) for i in (vi.get("industryIdentifiers") or [])):
            sc += 1.5
        if (vi.get("description") or "").strip():
            sc += 1.0
        if sc > best_score:
            best_score, best = sc, item
    return best or items[0]


def _idval(i: dict) -> str:
    # Google Books uses "identifier" (historically "value"); accept both.
    return (i.get("identifier") or i.get("value") or "").strip()


def _extract_book(item: dict) -> dict:
    vi = item.get("volumeInfo", {})
    ids = vi.get("industryIdentifiers", []) or []
    isbn = ""
    for pref in ("ISBN_13", "ISBN_10"):
        for i in ids:
            v = _idval(i)
            if i.get("type") == pref and v:
                isbn = v
                break
        if isbn:
            break
    # Only real ISBN-13 / ISBN-10 values are kept in the isbn column; other
    # identifiers (OCLC, LCCN, IND, ...) are intentionally not used.
    desc = vi.get("description", "") or ""
    desc = re.sub(r"<[^>]+>", " ", desc)
    desc = html.unescape(desc)
    desc = re.sub(r"\s+", " ", desc).strip()
    return {
        "title": vi.get("title", "") or "",
        "author": ", ".join(vi.get("authors", []) or []),
        "isbn": isbn,
        "overview": desc,
        "info_link": vi.get("webBookLink", "") or vi.get("infoLink", ""),
    }


# --------------------------------------------------------------------------- #
# Amazon (link is deterministic; kindle/chapters are best-effort)
# --------------------------------------------------------------------------- #
def build_amazon_link(isbn: str, title: str, author: str) -> str:
    q = isbn or f"{title} {author}".strip()
    return "https://www.amazon.com/s?k=" + urllib.parse.quote(q)


def amazon_best_effort(isbn: str, title: str, author: str) -> tuple[str, str]:
    """Opt-in. Tries Amazon for a Kindle flag + a chapter list. Usually blocked."""
    import requests

    q = isbn or f"{title} {author}".strip()
    url = "https://www.amazon.com/s?k=" + urllib.parse.quote(q)
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        r = requests.get(url, headers=headers, timeout=25)
        if r.status_code != 200:
            return "N/A", "N/A"
        txt = r.text
        kindle = "Y" if re.search(r"\bKindle\b", txt) else "N"
        chapters: list[str] = []
        m = re.search(
            r"Chapters(.+?)(?:Product details|From the Author|Customer reviews)",
            txt,
            re.S,
        )
        if m:
            chapters = [
                re.sub(r"<[^>]+>", "", x).strip()
                for x in re.findall(r"<(?:span|div|li)[^>]*>([^<]{3,80})</(?:span|div|li)>", m.group(1))
            ]
        return kindle, ("; ".join(chapters) if chapters else "N/A")
    except Exception:
        return "N/A", "N/A"


# --------------------------------------------------------------------------- #
# Confidence / review flagging
# --------------------------------------------------------------------------- #
def _author_ok(author: str) -> bool:
    a = (author or "").strip()
    if not a or len(a) > 80:
        return False
    if re.search(r"\b(professor of|director of|program in|department of|university of)\b", a, re.I):
        return False
    if re.search(r"\b(editor|edited by)\b", a, re.I) and len(a) > 40:
        return False
    return True


def _title_ok(title: str) -> bool:
    t = (title or "").strip()
    if not t or len(t) < 2 or len(t) > 140:
        return False
    if re.search(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]", t):  # CJK / kana / hangul
        return False
    if re.search(r"\b(dvd|cd|blu-ray|multi entry|passport|ticket|invoice|receipt)\b", t, re.I):
        return False
    letters = [c for c in t if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.85 and ";" in t:
        return False
    return True


def score_row(row: dict) -> tuple[str, str, str]:
    """Return (confidence, needs_review, review_reason) for a book row."""
    reasons: list[str] = []
    has_isbn = bool(re.fullmatch(r"(\d{9}[\dXx]|\d{13})", (row.get("isbn") or "").strip()))
    has_overview = bool((row.get("overview") or "").strip())
    author_ok = _author_ok(row.get("author", ""))
    title_ok = _title_ok(row.get("title", ""))

    score = 0
    if has_isbn:
        score += 3
    else:
        reasons.append("no_isbn")
    if has_overview:
        score += 2
    else:
        reasons.append("no_overview")
    if author_ok:
        score += 1
    else:
        reasons.append("author_messy")
    if title_ok:
        score += 1
    else:
        reasons.append("title_misread")

    if (not has_isbn) or (not title_ok) or (not author_ok):
        confidence = "low"
    elif score >= 7:
        confidence = "high"
    else:
        confidence = "medium"

    needs_review = "N" if confidence == "high" else "Y"
    return confidence, needs_review, "; ".join(reasons)


# --------------------------------------------------------------------------- #
# CSV output + dedup
# --------------------------------------------------------------------------- #
FIELDNAMES = [
    "title",
    "author",
    "isbn",
    "amazon_link",
    "kindle_edition",
    "chapter_list",
    "overview",
    "source_image",
    "confidence",
    "needs_review",
    "review_reason",
]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def dedup_key(row: dict) -> str:
    isbn = (row.get("isbn") or "").strip().lower()
    if isbn:
        return f"isbn:{isbn}"
    return f"ta:{_norm(row.get('title',''))}|{_norm(row.get('author',''))}"


def existing_keys(csv_path: str) -> set[str]:
    keys: set[str] = set()
    if not os.path.exists(csv_path):
        return keys
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            keys.add(dedup_key(row))
    return keys


def append_rows(csv_path: str, rows: list[dict]) -> None:
    new = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDNAMES})


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def process_image(
    path: str,
    args: argparse.Namespace,
    seen: set[str],
) -> list[dict]:
    base = os.path.basename(path)
    try:
        raw = vision_books(
            path,
            base=args.vision_base,
            model=args.vision_model,
            key=args.vision_key,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
    except Exception as e:
        log(f"  vision failed for {base}: {e}")
        return []

    books = parse_books_json(raw, args.max_books_per_image)
    if not books:
        log(f"  no books parsed from {base}")
        return []
    log(f"  {base}: {len(books)} book(s)")

    rows: list[dict] = []
    for b in books:
        title, author = b["title"], b["author"]
        isbn, overview = "", ""
        if not args.no_enrich:
            retries = 3 if args.api_key else 1
            info = google_books_lookup(title, author, args.api_key, retries=retries)
            if info:
                # Keep the title/author exactly as read from the cover (clean and
                # matches the physical book); use Google Books only for ISBN + blurb.
                isbn = info.get("isbn", "")
                overview = info.get("overview", "")

        kindle, chapters = ("N/A", "N/A")
        if args.try_amazon:
            kindle, chapters = amazon_best_effort(isbn, title, author)

        row = {
            "title": title,
            "author": author,
            "isbn": isbn,
            "amazon_link": build_amazon_link(isbn, title, author),
            "kindle_edition": kindle,
            "chapter_list": chapters,
            "overview": overview,
            "source_image": base,
        }
        row["confidence"], row["needs_review"], row["review_reason"] = score_row(row)
        key = dedup_key(row)
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


def load_env_files() -> None:
    """Populate os.environ from KEY=VALUE .env files (cwd first, then parent).

    Real environment variables win; this only fills in what's missing, so
    GOOGLE_BOOKS_API_KEY in ../.env is picked up without exporting it.
    """
    here = os.path.abspath(os.getcwd())
    for path in (os.path.join(here, ".env"), os.path.join(os.path.dirname(here), ".env")):
        try:
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, _, v = line.partition("=")
                    k, v = k.strip(), v.strip().strip("'\"")
                    if k and k not in os.environ:
                        os.environ[k] = v
        except OSError:
            continue


def main() -> None:
    load_env_files()
    default_drive = "https://drive.google.com/drive/folders/1eoyqwCkkFYmTMG5fQZ4R8RGeLXdl8koo"
    ap = argparse.ArgumentParser(
        description="OCR book-cover photos and append metadata rows to a CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("drive", nargs="?", default=default_drive,
                    help="Google Drive folder URL or id (omit when using --local-dir)")
    ap.add_argument("--local-dir", help="Process images from this local directory instead of Drive")
    ap.add_argument("--download-dir", default="covers", help="Where to download Drive images")
    ap.add_argument("--out", default="books_shirky.csv", help="Output CSV path (appended)")
    ap.add_argument("--api-key", default=os.environ.get("GOOGLE_BOOKS_API_KEY", ""),
                    help="Google Books API key (or env GOOGLE_BOOKS_API_KEY)")
    ap.add_argument("--no-enrich", action="store_true",
                    help="Skip Google Books enrichment (leave isbn/overview blank)")
    ap.add_argument("--vision-base", default=os.environ.get("VISION_BASE", "http://localhost:11434/v1"))
    ap.add_argument("--vision-model", default=os.environ.get("VISION_MODEL", "qwen4:latest"))
    ap.add_argument("--vision-key",
                    default=os.environ.get("OLLAMA_API_KEY") or os.environ.get("OPENAI_API_KEY") or "ollama")
    ap.add_argument("--max-tokens", type=int, default=16000,
                    help="Max tokens for vision responses (qwen4 reasons before answering; at 8000 a dense "
                         "cover-grid photo intermittently exhausts the budget before any content is emitted)")
    ap.add_argument("--max-books-per-image", type=int, default=25, help="Safety cap on books per photo")
    ap.add_argument("--limit", type=int, default=0, help="Process only the first N images (0 = all)")
    ap.add_argument("--try-amazon", action="store_true",
                    help="Best-effort Amazon lookup for kindle/chapters (often blocked)")
    ap.add_argument("--force", action="store_true",
                    help="Append even if the book already exists in the CSV (bypass de-dup)")
    ap.add_argument("--timeout", type=int, default=180, help="Per vision-request timeout (seconds)")
    args = ap.parse_args()

    images = collect_images(args)
    if args.limit > 0:
        images = images[: args.limit]
    log(f"Processing {len(images)} image(s).")

    seen = existing_keys(args.out) if not args.force else set()
    new_rows: list[dict] = []
    for path in images:
        log(f"-> {os.path.basename(path)}")
        new_rows.extend(process_image(path, args, seen))

    if new_rows:
        append_rows(args.out, new_rows)
    log(f"Done. Appended {len(new_rows)} row(s) to {args.out}.")


if __name__ == "__main__":
    main()
