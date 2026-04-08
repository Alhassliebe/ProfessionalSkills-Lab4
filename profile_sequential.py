"""
Profiling the sequential baseline.

Two levels of measurement:
  - coarse : manual perf_counter around each pipeline stage
  - fine   : cProfile to find the most expensive functions

Run:
    python profiling.py
"""

import cProfile
import pstats
import io
import time
from collections import Counter
from pathlib import Path

# Reuse everything from the sequential baseline
from word_count_sequential import (
    load_ud_texts,
    build_all_chunks,
    map_chunk,
    reduce_counts,
    DATA_DIR,
    CHUNK_SIZE,
)


# =========================================================================== #
#  Coarse timing — one timer per pipeline stage
# =========================================================================== #

def run_with_timings() -> Counter:
    timings = {}

    t = time.perf_counter()
    texts = load_ud_texts(DATA_DIR)
    timings["load_ud_texts"] = time.perf_counter() - t

    t = time.perf_counter()
    chunks = build_all_chunks(texts, CHUNK_SIZE)
    timings["build_chunks"] = time.perf_counter() - t

    t = time.perf_counter()
    local_counts = [map_chunk(chunk) for chunk in chunks]
    timings["map"] = time.perf_counter() - t

    t = time.perf_counter()
    global_counts = reduce_counts(local_counts)
    timings["reduce"] = time.perf_counter() - t

    total = sum(timings.values())
    print("\n── Coarse timing ──────────────────────────────────")
    for stage, secs in timings.items():
        print(f"  {stage:<20}  {secs:.3f}s  ({100*secs/total:.1f}%)")
    print(f"  {'TOTAL':<20}  {total:.3f}s")

    return global_counts


# =========================================================================== #
#  Fine profiling — cProfile over the full pipeline
# =========================================================================== #

def run_with_cprofile() -> None:
    profiler = cProfile.Profile()
    profiler.enable()

    texts  = load_ud_texts(DATA_DIR)
    chunks = build_all_chunks(texts, CHUNK_SIZE)
    local  = [map_chunk(c) for c in chunks]
    reduce_counts(local)

    profiler.disable()

    buf = io.StringIO()
    stats = pstats.Stats(profiler, stream=buf)
    stats.strip_dirs()
    stats.sort_stats("cumulative")
    stats.print_stats(15)          # top 15 functions

    print("\n── cProfile (top 15 by cumulative time) ───────────")
    print(buf.getvalue())


# =========================================================================== #
#  Main
# =========================================================================== #

if __name__ == "__main__":
    print("=" * 52)
    print("  Profiling: sequential word-count baseline")
    print("=" * 52)

    print("\n[1] Coarse stage timings")
    run_with_timings()

    print("\n[2] cProfile (full pipeline)")
    run_with_cprofile()