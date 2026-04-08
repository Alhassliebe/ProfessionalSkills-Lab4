"""
Sequential word-count baseline over CoNLL-U / UD corpora.

Pipeline:
  1. Load .conllu files recursively from data/
  2. Validate encoding and CoNLL-U structure
  3. Extract and filter lexical tokens (drop function words by UPOS)
  4. Group sentences into chunks of CHUNK_SIZE
  5. Map: count words per chunk → list[Counter]
  6. Reduce: merge into one global Counter

Dependencies:
  pip install conllu
"""

import re
import time
from pathlib import Path
from collections import Counter

from conllu import parse

# ── Config ───────────────────────────────────────────────────────────────────

DATA_DIR   = Path("data")
CHUNK_SIZE = 50

FUNCTION_POS = {"ADP", "CCONJ", "SCONJ", "PART", "PRON", "AUX", "DET"}
_TOKEN_RE    = re.compile(r"^[а-яёa-z]+$", re.IGNORECASE)

# ── I/O ──────────────────────────────────────────────────────────────────────

def read_file(path: Path) -> str | None:
    for enc in ("utf-8", "utf-8-sig", "cp1251"):
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, LookupError):
            continue
    print(f"  SKIP  {path.name} — unreadable encoding")
    return None


def load_conllu_files(data_dir: Path) -> list[tuple[str, str]]:
    paths = sorted(data_dir.rglob("*.conllu"))
    if not paths:
        raise FileNotFoundError(f"No .conllu files in '{data_dir}'")
    return [(p.name, text) for p in paths if (text := read_file(p)) is not None]

# ── Token filtering ───────────────────────────────────────────────────────────

def keep_token(token: dict) -> bool:
    return (
        isinstance(token.get("id"), int)
        and bool(token.get("form"))
        and token.get("upos") not in FUNCTION_POS
        and bool(_TOKEN_RE.match(token["form"]))
    )


def extract_tokens(sentence) -> list[str]:
    return [token["form"].lower() for token in sentence if keep_token(token)]

# ── Load + validate ───────────────────────────────────────────────────────────

def load_ud_texts(data_dir: Path) -> list[tuple[str, list[list[str]]]]:
    results = []

    for filename, raw in load_conllu_files(data_dir):
        try:
            parsed = parse(raw)
        except Exception as exc:
            print(f"  [!] {filename} — parse error: {exc}")
            continue

        if not parsed:
            print(f"  [!] {filename} — 0 sentences, skipping")
            continue

        sentences = [toks for s in parsed if (toks := extract_tokens(s))]
        n_raw  = sum(sum(1 for t in s if isinstance(t.get("id"), int)) for s in parsed)
        n_kept = sum(len(s) for s in sentences)

        print(f"  ok  {filename:<45} {len(parsed):>5} sents  "
              f"{n_raw:>7} raw  {n_kept:>7} kept")
        results.append((filename, sentences))

    return results

# ── Chunking ──────────────────────────────────────────────────────────────────

def make_chunks(sentences: list[list[str]], chunk_size: int) -> list[str]:
    chunks = []
    for i in range(0, len(sentences), chunk_size):
        flat = [tok for sent in sentences[i:i + chunk_size] for tok in sent]
        if flat:
            chunks.append(" ".join(flat))
    return chunks


def build_all_chunks(
    texts: list[tuple[str, list[list[str]]]],
    chunk_size: int,
) -> list[str]:
    all_chunks = []
    for filename, sentences in texts:
        chunks = make_chunks(sentences, chunk_size)
        all_chunks.extend(chunks)
        print(f"  {filename:<45} → {len(chunks):>4} chunks")
    return all_chunks

# ── Map / Reduce ──────────────────────────────────────────────────────────────

def map_chunk(chunk: str) -> Counter:
    return Counter(chunk.split())


def reduce_counts(counters: list[Counter]) -> Counter:
    total: Counter = Counter()
    for c in counters:
        total.update(c)
    return total


def run_sequential(chunks: list[str]) -> tuple[Counter, float]:
    t = time.perf_counter()
    counts = reduce_counts([map_chunk(c) for c in chunks])
    return counts, time.perf_counter() - t

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> Counter:
    print("=" * 60)
    print("  Sequential Word Count Baseline  (function words excluded)")
    print("=" * 60)

    print(f"\n[1] Loading from '{DATA_DIR}/' ...")
    texts = load_ud_texts(DATA_DIR)
    if not texts:
        return Counter()

    print(f"\n[2] Building chunks (size = {CHUNK_SIZE}) ...")
    chunks = build_all_chunks(texts, CHUNK_SIZE)
    print(f"    Total chunks: {len(chunks):,}")

    print("\n[3] Running sequential map+reduce ...")
    counts, elapsed = run_sequential(chunks)

    print("\n" + "=" * 60)
    print(f"  Unique words : {len(counts):,}")
    print(f"  Total tokens : {sum(counts.values()):,}")
    print(f"  Elapsed      : {elapsed:.3f} s")
    print(f"\n  Top 20 words:")
    print(f"  {'word':<25} {'count':>8}")
    print(f"  {'-'*25} {'-'*8}")
    for word, freq in counts.most_common(20):
        print(f"  {word:<25} {freq:>8,}")

    return counts


if __name__ == "__main__":
    main()
