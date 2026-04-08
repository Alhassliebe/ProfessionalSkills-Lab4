# Lab 4 — Sequential vs Parallel Word Count

**Muravyeva Alena, st№ 22519235**

Word frequency counting over a CoNLL-U corpus, with profiling and parallelisation experiments.

---

## Files

| File | Description |
|------|-------------|
| `word_count_sequential.py` | Sequential baseline: load → validate → extract tokens → chunk → map → reduce |
| `word_count_parallel_map.py` | Parallel map over chunks: threads, processes, joblib (4 workers each) |
| `word_count_parallel.py` | Parallel file loading via joblib (one process per file) |
| `profile_sequential.py` | Profiling the sequential baseline: coarse stage timings + cProfile |
| `report.md` | Full analysis: pipeline description, profiling results, parallelisation experiments, conclusions |

---

## Data

Place `.conllu` files in `data/` (not tracked by git due to file size).  
The experiments used four parts of *War and Peace* from the Universal Dependencies corpus.

---

## Setup

```bash
pip install conllu joblib
```

## Usage

```bash
python word_count_sequential.py     # baseline
python profile_sequential.py        # profiling
python word_count_parallel_map.py   # parallel map benchmark
python word_count_parallel.py       # parallel file loading
```
