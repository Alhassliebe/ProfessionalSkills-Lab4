"""
Parallel word-count over CoNLL-U parsing using joblib (process-based).

Profiling showed that 98.8% of runtime is spent in load_ud_texts
(CoNLL-U parsing). Map and reduce together take < 1%.
Therefore we parallelise file loading/parsing, not map/reduce.

Each worker process handles one .conllu file independently.
Results are collected and passed to the same sequential map+reduce.

Dependencies:
  pip install conllu joblib
"""

import time
from pathlib import Path
from collections import Counter

from joblib import Parallel, delayed

from word_count_sequential import (
    DATA_DIR,
    CHUNK_SIZE,
    read_file,
    parse,
    extract_tokens,
    make_chunks,
    map_chunk,
    reduce_counts,
)

# ── Per-file worker (runs in a separate process) ──────────────────────────────

def load_one_file(path: Path, data_dir: Path) -> tuple[str, list[list[str]]] | None:
    """Parse one .conllu file and return filtered sentence token lists."""
    raw = read_file(path)
    if raw is None:
        return None

    try:
        parsed = parse(raw)
    except Exception as exc:
        print(f"  [!] {path.name} — parse error: {exc}")
        return None

    if not parsed:
        return None

    sentences = [toks for s in parsed if (toks := extract_tokens(s))]
    filename  = str(path.relative_to(data_dir))
    n_raw     = sum(sum(1 for t in s if isinstance(t.get("id"), int)) for s in parsed)
    n_kept    = sum(len(s) for s in sentences)

    print(f"  ok  {filename:<45} {len(parsed):>5} sents  "
          f"{n_raw:>7} raw  {n_kept:>7} kept")

    return filename, sentences

# ── Parallel loading ──────────────────────────────────────────────────────────

def load_ud_texts_parallel(
    data_dir: Path,
    n_jobs: int = -1,
) -> list[tuple[str, list[list[str]]]]:
    """
    Parse all .conllu files in parallel.
    n_jobs=-1 uses all available CPU cores.
    """
    paths = sorted(data_dir.rglob("*.conllu"))
    if not paths:
        raise FileNotFoundError(f"No .conllu files in '{data_dir}'")

    results = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(load_one_file)(p, data_dir) for p in paths
    )

    return [r for r in results if r is not None]

# ── Main ──────────────────────────────────────────────────────────────────────

def run_parallel(n_jobs: int = -1) -> tuple[Counter, dict]:
    timings = {}

    t = time.perf_counter()
    texts = load_ud_texts_parallel(DATA_DIR, n_jobs=n_jobs)
    timings["load_ud_texts (parallel)"] = time.perf_counter() - t

    t = time.perf_counter()
    chunks = []
    for _, sentences in texts:
        chunks.extend(make_chunks(sentences, CHUNK_SIZE))
    timings["build_chunks"] = time.perf_counter() - t

    t = time.perf_counter()
    local_counts = [map_chunk(c) for c in chunks]
    timings["map"] = time.perf_counter() - t

    t = time.perf_counter()
    counts = reduce_counts(local_counts)
    timings["reduce"] = time.perf_counter() - t

    return counts, timings


def main() -> Counter:
    print("=" * 60)
    print("  Parallel Word Count  (joblib, loky backend)")
    print("  Bottleneck parallelised: CoNLL-U file parsing")
    print("=" * 60)

    print(f"\n[1] Loading from '{DATA_DIR}/' in parallel ...")
    counts, timings = run_parallel(n_jobs=-1)

    total = sum(timings.values())
    print("\n── Timing breakdown ────────────────────────────────")
    for stage, secs in timings.items():
        print(f"  {stage:<35}  {secs:.3f}s  ({100*secs/total:.1f}%)")
    print(f"  {'TOTAL':<35}  {total:.3f}s")

    print(f"\n  Unique words : {len(counts):,}")
    print(f"  Total tokens : {sum(counts.values()):,}")
    print(f"\n  Top 20 words:")
    print(f"  {'word':<25} {'count':>8}")
    print(f"  {'-'*25} {'-'*8}")
    for word, freq in counts.most_common(20):
        print(f"  {word:<25} {freq:>8,}")

    return counts


if __name__ == "__main__":
    main()
