# Evidence-grounded hallucination-type classification in machine-generated peer reviews

Given one sentence from a machine-generated peer review and the PDF of the paper it reviews, the system labels the type of hallucination in the sentence. It retrieves evidence from the PDF and classifies with a QLoRA-tuned Qwen2.5-3B, reaching **0.7788** macro-F1 on the hidden test set.

## Problem

| Label | The statement gets wrong... |
| ----- | --------------------------- |
| `Attribution` | a source, citation, prior work, or paper section |
| `Entity` | a concrete object (model, method, dataset, metric, organization): inserted, swapped, missing, or misnamed |
| `Number` | an exact value, percentage, count, rank, or measurement |
| `Overgeneralization` | the scope: a local result stated as universal or fully proven |
| `Temporal` | time, date, tense, certainty, or modality |

The statement alone is not enough; it has to be checked against evidence anywhere in a long PDF. The ~5,695 training examples are also imbalanced, 14.7:1 between the largest class (`Attribution`, ~33.5%) and the smallest (`Temporal`, ~2.3%), and macro-F1 weights every class equally.

## Approach

![Retrieval and classification pipeline](figures/pipeline.svg)

Details the diagram leaves out:

- [`parse.py`](parse.py) finds headings from keywords, numbered title patterns, and font size or bold relative to the body font, and skips front matter and the bibliography.
- BM25 sits next to dense retrieval because the label often hinges on exact anchors (citation markers, model names, years, table numbers) that dense search can miss. Retrieved passages are sorted by reranker score before the 10,000-character evidence budget is applied, so the best passage is never cut.
- [`train.py`](train.py): 4-bit QLoRA, `r = 64`, `alpha = 128`, dropout 0.05, all attention and MLP projections, `MAX_SEQ_LENGTH = 10000`. The prompt gives an ordered decision procedure and asks for the label only; loss is on the label tokens only. Class balance comes from effective-number weights (β = 0.999) in a `WeightedRandomSampler`.
- [`inference.py`](inference.py) decodes each seed's adapter greedily (seeds 42, 9222, 786349) and votes in a fixed seed order, so the output is reproducible.

## Results

Hidden test set: **0.7788** macro-F1 with the configuration above.

Per-class F1 from one representative single-seed development run (development macro-F1 ≈ 0.540), a diagnostic snapshot rather than the final score:

| Class | Development F1 |
| ----- | -------------- |
| Attribution | 0.6846 |
| Entity | 0.6517 |
| Number | 0.4120 |
| Overgeneralization | 0.7143 |
| Temporal | 0.2360 |

The two rare classes are hardest. Most remaining errors are boundary confusions (`Entity` vs `Attribution`, `Overgeneralization` vs `Entity`, `Attribution` vs `Overgeneralization`), since one review sentence often holds a named object, a citation-like claim and a broad conclusion at once. [`EXPERIMENTS.md`](EXPERIMENTS.md) has the run-by-run progression, prompt variants, error analysis and two implementation pitfalls.

## How to run

`for s in 42 9222 786349; do python train.py --seed $s; done && python inference.py --data_dir dataset --cache_dir data_cache --adapter_dir adapter_checkpoint --output_csv predictions.csv` (CUDA GPU; the 10,000-token context was sized for an A100-class card). The dataset goes under `dataset/` (`train.csv`, `dev.csv`, `test.csv`, `classes.json`, `paper_evidence/{train,dev,test}/`) and is not in git.

## What I wrote vs what was provided

| Provided | Written by me |
| -------- | ------------- |
| Task, label set, review statements, paper PDFs, hidden test set and scorer | `parse.py`, `train.py`, `inference.py`, `main.ipynb`, `EXPERIMENTS.md` |
| Third-party models: `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`, `BAAI/bge-large-en-v1.5`, `BAAI/bge-reranker-v2-m3` | |
