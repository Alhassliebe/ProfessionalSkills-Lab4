# Sequential vs Parallel Word Count

**This project was done by:** Muravyeva Alena (st№ 22519235)  
**Important note:** I used Claude to clean up my code, organise files, and create this report.

---

## 1. Experimental Setup

- **Timing:** `time.perf_counter()`, 5 runs per version, no warm-up
- **CPU:** Apple M1, 8 cores (4 performance + 4 efficiency)
- **RAM:** 8 GB
- **OS:** macOS 15.6.1
- **Python:** 3.11.7

cProfile run separately (1 run) to avoid distorting timing measurements.

---

## 2. Dataset

Four books of *War and Peace* in CoNLL-U format (Universal Dependencies annotation).

| File | Sentences | Raw tokens | Kept tokens |
|------|----------:|-----------:|------------:|
| Part 1 | 19,682 | 340,910 | 164,604 |
| Part 2 | 17,748 | 319,780 | 147,634 |
| Part 3 | 18,290 | 335,462 | 160,606 |
| Part 4 | 14,076 | 279,246 | 131,758 |
| **Total** | **69,796** | **1,275,398** | **604,602** |

Kept tokens are lexical content words after removing function words by UPOS tag (`ADP`, `CCONJ`, `SCONJ`, `PART`, `PRON`, `AUX`, `DET`). Filtering removes ~53% of tokens. The corpus was split into **1,335 chunks** of 50 sentences each.

---

## 3. Sequential Baseline

### 3.1 Pipeline

1. Load `.conllu` files recursively from `data/`, encoding fallback (`utf-8` → `utf-8-sig` → `cp1251`)
2. Validate each file: non-empty, parseable as CoNLL-U
3. Extract tokens: integer token ID only (skip multiword/empty nodes), Cyrillic/Latin form, UPOS not in function-word set, lowercased
4. Group sentences into chunks of 50 → each chunk is a whitespace-joined token string
5. **Map:** `Counter(chunk.split())` per chunk → `list[Counter]`
6. **Reduce:** merge all partial counters via `Counter.update()` → single global `Counter`

### 3.2 Timing

| Stage | Time (s) | Share |
|------|---------:|------:|
| load_ud_texts | 12.593 | 98.8% |
| build_chunks  | 0.022  | 0.2%  |
| map           | 0.068  | 0.5%  |
| reduce        | 0.061  | 0.5%  |
| **TOTAL**     | **12.744** | 100% |

---

### 3.3 Profiling

cProfile on the sequential run (instrumented total: 30.4s; ~2.4× overhead vs uninstrumented — relative proportions remain valid):

| Function | Cum. time (s) | Description |
|----------|-------------:|-------------|
| `load_ud_texts` | 30.18 | full entry point |
| `conllu.parse` | 26.69 | CoNLL-U parsing |
| `parse_token_and_metadata` | 24.73 | per-token parsing |
| `parse_line` | 23.21 | per-line parsing |
| regex `fullmatch` | 6.03 | token validation |
| `_compile` | 4.71 | regex recompilation |

**Bottleneck: the `conllu` parser.** 98.8% of runtime is inside `load_ud_texts`, and within it, almost all time is spent in `conllu.parse`. The parser calls `_compile` ~5 million times — regex is recompiled per token rather than cached — and processes ~1.275M lines through a chain of Python-level functions. This is CPU-bound work, not I/O-bound.

Map and reduce together: **1% of total time.**

---

## 4. Parallel Map over Chunks

The map phase distributes naturally across workers: each chunk is independent, and partial counters are merged afterwards. Three implementations were tested with 4 workers, 5 runs each. Data loading was sequential and excluded from timing.

### 4.1 Implementations

- **Threads** (`ThreadPoolExecutor`)
- **Processes** (`ProcessPoolExecutor`)
- **Joblib** (`loky` backend)

### 4.2 Results

| Version | Mean (s) | Min (s) | Max (s) | Speed-up |
|--------|--------:|-------:|-------:|---------:|
| Sequential | 0.1402 | 0.1360 | 0.1495 | 1.00× |
| Threads (4) | 0.1608 | 0.1467 | 0.1803 | 0.87× |
| Processes (4) | 0.3754 | 0.3551 | 0.4241 | 0.37× |
| Joblib loky (4) | 0.1900 | 0.1546 | 0.3043 | 0.74× |

All parallel variants are **slower** than the sequential baseline.

### 4.3 Why there is no speedup

- Each chunk is just Counter(string.split()) — a trivial operation taking microseconds. Launching workers, sending data to them, and collecting results back takes longer than the computation itself. The more workers, the more this overhead grows.

Beyond that, map is only 0.5% of total runtime. Even if it ran infinitely fast, total time would drop from 12.744s to 12.680s. The other 99% — parsing — stays the same regardless.

---

## 5. Parallel File Loading

Since profiling showed that parsing is the actual bottleneck, a second parallel version was implemented that parallelises `load_ud_texts` — one process per file — leaving map and reduce sequential.

| Version | Time (s) | Speed-up |
|--------|--------:|---------:|
| Sequential | 12.744 | 1.00× |
| Parallel loading (joblib, loky, n_jobs=-1) | 5.268 | **2.42×** |

Why is the speedup less than 4x (since we have 4 files)? 
- Book 1 has 40% more sentences than Book 4, so the slowest process sets wall-clock time;
- Process startup and result serialisation also add fixed overhead.

---

## 6. Conclusion

| Version | Total time (s) | Speed-up |
|--------|---------------:|---------:|
| Sequential | 12.744 | 1.00× |
| Parallel map — threads | ~12.76 (map: 0.1608s) | ≈ 1.00× |
| Parallel map — processes | ~12.86 (map: 0.3754s) | < 1× |
| Parallel map — joblib | ~12.80 (map: 0.1900s) | ≈ 1.00× |
| Parallel loading — joblib | 5.268 | **2.42×** |

Parallelising the map phase produced no speedup — and in the case of processes, made things slower. The reason is not an implementation flaw: map takes 0.5% of total runtime, so even perfect parallelism there is irrelevant. Overhead from worker management and IPC exceeds the computation cost for chunks of the chosen size 50sent.

Meaningful speedup came only from parallelising the actual bottleneck: CoNLL-U file parsing. This required identifying the bottleneck first through profiling — without it, the natural choice (parallelise the map phase) would have wasted effort on the wrong stage.
