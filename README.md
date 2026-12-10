# qwen4

Test bed for qwen4 served through Ollama (`http://127.0.0.1:11434`) and driven by
the Claude Code harness. Everything here is public by explicit owner choice,
including the book-cover photographs in `covers/`.

## ocr_books.py

Builds `books_shirky.csv` from photographs of book covers:

1. Downloads the source photos from a public Google Drive folder (`gdown`) or reads `--local-dir`.
2. Asks the vision model (default: local Ollama `qwen4:latest`) to enumerate every book in each photo.
3. Enriches each book via the Google Books API (ISBN + overview); the key is read from `--api-key`,
   `GOOGLE_BOOKS_API_KEY`, or a `.env` file (cwd, then parent).
4. Appends one row per book, de-duplicated by ISBN (or title+author) so re-runs are safe.

Columns: `title, author, isbn, amazon_link, kindle_edition, chapter_list, overview,`
plus provenance (`source_image, confidence, needs_review, review_reason`).
`kindle_edition` / `chapter_list` default to `N/A` (Amazon blocks scraping; `--try-amazon`
is a best-effort attempt). `amazon_link` is an ISBN-based Amazon *search* URL.

qwen4 notes learned the hard way:

- It **is** vision-capable through Ollama's OpenAI-compatible endpoint (~40 s per dense photo).
- It is a **reasoning model**: at `--max-tokens 8000` a dense multi-book photo intermittently
  returns nothing (reasoning exhausts the budget); the default is now 16000.
- Mild nondeterminism at temperature 0 (the same photo yielded different low-confidence rows
  on different passes) — hence the `needs_review` flags.

Run: `python3 ocr_books.py` from this directory (Drive folder is the default source).

## Files

- `books_shirky.csv` — 76 book rows from the 12 cover photos.
- `covers/` — the source photographs (public at owner's choice; re-downloaded from Drive on each run).
- `NOTES/prompt.md` — the request that started this project.
- `NOTES/BENCHMARK.md` — first-ten-prompt benchmark of this session (times, durations, token use),
  written by `~/ai_projects/claude-dotfiles/scripts/benchmark.py` via `/benchmark`.

Sibling projects live one level up in `~/ai_projects/books/`: `claude/` (its own repo) and `qwen3.8/`.