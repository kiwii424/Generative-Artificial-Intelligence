# Pathology multiple-choice QA with Llama-3.2-1B + LoRA

Fine-tunes `unsloth/Llama-3.2-1B-Instruct` (4-bit, LoRA) to answer pathology multiple-choice questions with a single letter. On a 916-question hold-out split it reaches **74.86%** accuracy, up from 71.11% for single-stage training.

## Problem

Each item is a question and four options; the model must output only `A`, `B`, `C` or `D`.
Labeled data: 9,158 questions in [`dataset/dataset.csv`](./dataset/dataset.csv). A further 907 unlabeled questions in [`dataset/benchmark.csv`](./dataset/benchmark.csv) are scored by an external evaluation server.

## Approach

![Training and inference pipeline](figures/pipeline.svg)

Everything is in [`main.py`](./main.py). Details the diagram leaves out:

- Prompt: a fixed six-shot template that ends at `[Answer]:`, so the model only completes the letter.
- LoRA: `r = 256`, `alpha = 512`, dropout 0.03, on all attention and MLP projections; `embed_tokens` and `lm_head` are also trained.
- Loss is computed only on the answer token (`DataCollatorForCompletionOnlyLM`), not on the shared prompt.
- Stage 1: batch 8 × grad-accum 16, cosine schedule, `adamw_8bit`, NEFTune noise α = 5. Stage 2 uses a learning rate 60× lower, so it corrects the mined mistakes without undoing stage 1.
- Decoding reads only the new tokens (`max_new_tokens = 5`), so the parser never picks up letters from the few-shot examples.

## Results

| Configuration | Hold-out accuracy (916 questions) |
| ------------- | --------------------------------- |
| Single-stage SFT | 71.11% |
| Two-stage + augmentation + hard-example mining | **74.86%** |

Both numbers are from the original project write-up; the repository keeps no run logs. Running `main.py` prints the hold-out accuracy and writes `val_error_report.csv` (every miss) plus answer-distribution, training-curve and confusion-matrix plots to `fine_tune_4/`.

## How to run

`pip install -r requirements.txt && python main.py` (needs a CUDA GPU for Unsloth and 4-bit `bitsandbytes`).

## What I wrote vs what was provided

| Provided | Written by me |
| -------- | ------------- |
| Question sets in `dataset/`, the evaluation server | `main.py`: prompt, augmentation, two-stage training, hard-example mining, voting, diagnostics |
| `unsloth/Llama-3.2-1B-Instruct` (third-party) | |
