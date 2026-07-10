# Evidence-Grounded Hallucination-Type Classification in Machine-Generated Peer Reviews

Large language models increasingly draft academic peer reviews, but the statements they produce can be unfaithful to the paper under review. Here I classify the *type* of hallucination in an individual review statement, grounded in the source paper's PDF, using a retrieval-augmented system. Given a review sentence and its paper, the pipeline parses the PDF, retrieves the most relevant passages with a hybrid dense/lexical retriever and a cross-encoder reranker, and asks a QLoRA-fine-tuned instruction model to assign one of five categories: `Attribution`, `Entity`, `Number`, `Overgeneralization`, or `Temporal`. The task is evidence-grounded rather than sentence-only, and the label distribution is imbalanced (up to 14.7:1), so the design centers on retrieval quality, class re-balancing, and deterministic multi-seed ensembling. My strongest configuration reaches macro F1 **0.7788**.

## Task

Each example pairs a single statement from a machine-generated peer review with the research paper it refers to. The goal is to classify *what kind of hallucination* the statement contains, judged against the paper as the source of truth. There are five categories:

|        Label           | Meaning |
| ------------ | --- |
| `Attribution` | A source, citation, prior work, or paper section is described incorrectly. |
| `Entity`      | A concrete object (model, method, dataset, metric, paper, organization) is inserted, swapped, missing, or misnamed. |
| `Number`      | An exact numeric value, percentage, count, rank, date-as-value, or measurement is wrong. |
| `Overgeneralization` | A local result is stretched into a universal, all-case, fully-proven, or future-general claim. |
| `Temporal` | The error concerns time, date, tense, certainty, or modality. |

Two things make this hard. The statement alone is not enough: the claim must be compared against evidence that can be scattered anywhere in a long PDF. And the classes are imbalanced. The training split contains roughly **5,695** examples, and the majority-to-minority ratio is about **14.7:1** (`Attribution` at ~33.5% versus `Temporal` at ~2.3%, with `Number` at ~4.4%). Under macro-averaged F1, minority-class recall dominates the score, so a model that is accurate overall can still score poorly. Evaluation is macro F1 on a hidden test set.

## Method

The pipeline runs in five stages: parse → chunk → retrieve → classify → ensemble.

`parse.py` handles PDF parsing with font-aware section detection. It uses PyMuPDF (`get_text("dict")`) to read text together with per-span font size and bold flags. Headings come from a combination of keyword matches, numbered title-case patterns, and font-size / bold cues relative to an estimated body-font size, with pre-abstract skipping, bibliography heuristics, and math-symbol filtering. The output is section-labelled text extracted from inconsistent academic layouts.

Chunking is section-aware. Parsed sections are packed into chunks (`CHUNK_TARGET_CHARS = 6800`, `CHUNK_MAX_CHARS = 9000`), and adjacent short same-section chunks are merged (`MERGE_MIN_CHARS = 3000`) so that lexical signals are not fragmented.

Retrieval is hybrid with reranking. For each review statement the retriever runs `BAAI/bge-large-en-v1.5` dense search and BM25 lexical search in parallel, fuses the two rankings with Reciprocal Rank Fusion, and reranks the fused candidates with the `BAAI/bge-reranker-v2-m3` cross-encoder, keeping the top **5** passages as evidence (`MAX_EVIDENCE_CHARS = 10000`). The lexical channel matters because hallucination types often hinge on exact anchors (citation markers, model names, metrics, years, table numbers) that a dense retriever can miss. Retrieved evidence is sorted by reranker score before the character budget is applied, so the highest-scoring passage is never truncated away.

`train.py` fine-tunes `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` in 4-bit with QLoRA (`LORA_R = 64`, `LORA_ALPHA = 128`, `LORA_DROPOUT = 0.05`, all attention and MLP projections as target modules) at `MAX_SEQ_LENGTH = 10000` so that evidence and a boundary-aware prompt fit intact. The prompt (`cot_lite v3`) gives the model an ordered internal decision procedure (cited-source content, named entity, over-broad claim, wrong numeric value, wrong time/tense/modality) and requires only the category name as output.

For class re-balancing I use effective-number weights (`beta = 0.999`) driving a `WeightedRandomSampler`, which gives minority classes more exposure without changing the label space or the output format. Loss is computed with `DataCollatorForCompletionOnlyLM`, so the model trains only on the answer span (completion-only loss) rather than on reconstructing the prompt or evidence.

Ensembling is deterministic. `inference.py` trains three seeds (`42`, `9222`, `786349`), decodes each greedily (`temperature = 0.0`, `do_sample = False`), and combines them with a fixed-order majority vote. This helps on boundary cases and keeps the pipeline reproducible.

## Results

My strongest configuration uses the long-context retrieval settings above, the `cot_lite v3` prompt, QLoRA on Qwen2.5-3B-Instruct (4-bit, r=64, α=128), and the fixed 3-seed greedy ensemble. It reaches macro F1 **0.7788**.

The table below reports per-class F1 on the development split from a representative single-seed development run (development macro F1 ≈ 0.540). It is a diagnostic snapshot, distinct from the final ensemble's score, and shows the class-level difficulty ordering that held throughout the project:

| Class | Development F1 |
| --- | --- |
| Attribution | 0.6846 |
| Entity | 0.6517 |
| Number | 0.4120 |
| Overgeneralization | 0.7143 |
| Temporal | 0.2360 |

The hardest classes are the two rare ones (`Number`, and especially `Temporal` at ~2.3% of the data). The dominant residual error modes are boundary confusions (`Entity` vs `Attribution`, `Overgeneralization` vs `Entity`, and `Attribution` vs `Overgeneralization`), which is expected because a single review sentence often contains a named object, a citation-like claim, and a broad conclusion at once. A fuller experimental log, prompt-variant comparison, and error analysis are in [EXPERIMENTS.md](./EXPERIMENTS.md).

## Repository layout

```text
.
├── README.md            # This overview
├── EXPERIMENTS.md        # Experiment progression, prompt variants, error analysis, gotchas
├── parse.py              # PyMuPDF font-aware PDF parser and section-aware chunker
├── train.py              # Retrieval + long-context QLoRA training (one adapter per seed)
├── inference.py          # Retrieval + deterministic 3-seed ensemble inference
├── main.ipynb            # Development notebook
├── requirements.txt      # Python dependencies
└── .gitignore
```

Large artifacts (datasets, caches, model checkpoints, and archives) are not tracked in git.

## Reproduction

The pipeline requires a CUDA GPU. Long-context QLoRA at `MAX_SEQ_LENGTH = 10000` is memory-intensive and was designed for an A100-class environment.

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

```text
dataset/
├── classes.json
├── train.csv
├── dev.csv
├── test.csv
└── paper_evidence/
    ├── train/
    ├── dev/
    └── test/
```

### 3. Train the seed adapters

```bash
python train.py --seed 42
python train.py --seed 9222
python train.py --seed 786349
```

Each command writes one adapter to `adapter_checkpoint/seed_<SEED>/`.

### 4. Run ensemble inference

```bash
python inference.py \
    --data_dir dataset \
    --cache_dir data_cache \
    --adapter_dir adapter_checkpoint \
    --output_csv predictions.csv
```

Inference reuses the parsing and retrieval caches, runs each seed adapter with greedy decoding, and writes the majority-vote predictions to `predictions.csv`.
