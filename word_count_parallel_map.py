"""
Parallel map over chunks — three variants.

Data loading is sequential (same as baseline).
Only the map phase is parallelised.

Profiling showed map = 0.5% of total runtime,
so we expect no meaningful speedup here.
That is the point.

Run:
    python word_count_parallel_map.py
"""

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

from joblib import Parallel, delayed

from word_count_sequential import (
    DATA_DIR, CHUNK_SIZE,
    load_ud_texts, build_all_chunks,
    map_chunk, reduce_counts,
)


# ── Parallel map variants ─────────────────────────────────────────────────────

def map_parallel_threads(chunks: list[str], n_workers: int = 4) -> list[Counter]:
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(map_chunk, chunks))


def map_parallel_processes(chunks: list[str], n_workers: int = 4) -> list[Counter]:
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        return list(pool.map(map_chunk, chunks))


def map_parallel_joblib(chunks: list[str], n_workers: int = 4) -> list[Counter]:
    return Parallel(n_jobs=n_workers, backend="loky")(
        delayed(map_chunk)(c) for c in chunks
    )


# ── Benchmark ─────────────────────────────────────────────────────────────────

def benchmark(label: str, map_fn, chunks: list[str], n_runs: int = 5) -> float:
    times = []
    for _ in range(n_runs):
        t = time.perf_counter()
        counts = reduce_counts(map_fn(chunks))
        times.append(time.perf_counter() - t)

    mean = sum(times) / len(times)
    print(f"  {label:<35}  mean={mean:.4f}s  "
          f"min={min(times):.4f}s  max={max(times):.4f}s")
    return mean


def main():
    print("=" * 60)
    print("  Parallel Map over Chunks")
    print("=" * 60)

    # Loading is sequential and excluded from timing — same for all variants
    print(f"\n[1] Loading data (sequential, not timed) ...")
    texts  = load_ud_texts(DATA_DIR)
    chunks = build_all_chunks(texts, CHUNK_SIZE)
    print(f"    {len(chunks)} chunks ready\n")

    print("[2] Benchmarking map phase (5 runs each)\n")

    t_seq = benchmark(
        "Sequential (baseline)",
        lambda c: [map_chunk(x) for x in c],
        chunks,
    )
    t_thr = benchmark("Threads (4 workers)",    lambda c: map_parallel_threads(c, 4),   chunks)
    t_prc = benchmark("Processes (4 workers)",  lambda c: map_parallel_processes(c, 4), chunks)
    t_jbl = benchmark("Joblib loky (4 workers)", lambda c: map_parallel_joblib(c, 4),   chunks)

    print("\n── Speed-up vs sequential ──────────────────────────")
    for label, t in [("Threads", t_thr), ("Processes", t_prc), ("Joblib", t_jbl)]:
        print(f"  {label:<20}  {t_seq/t:.2f}×")


if __name__ == "__main__":
    main()
