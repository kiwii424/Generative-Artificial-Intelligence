# Experiments and Findings

This is the experimental log for the classifier: the prompt and training variants I tried, the resulting per-class behaviour on the development split, the dominant error modes, and two implementation details that were required for training to converge. All numbers here come from runs logged during development. Scores reported on a hidden test set are macro F1.

## 1. Experimental Progression

I developed the system in stages. Each stage was evaluated on the full development split (1,777 examples) with macro-averaged F1, and promising configurations were then submitted to the evaluation server.

### Stage 0 — First complete run

The first end-to-end run used aggressive minority-class augmentation (both `Number` and `Temporal` up-sampled to 1,500 synthetic rows), no class weighting, a plain zero-shot instruction prompt, and a relatively long training schedule (`learning_rate = 5e-5`, 3 epochs, `MAX_SEQ_LENGTH = 4096`).

- Development macro F1: **0.4264** (accuracy 0.5121).
- `Temporal` precision collapsed to **0.06**: the model treated `Temporal` as a fallback label for long or complex inputs rather than as a genuine time/tense/modality error.
- Diagnosis: the long schedule combined with mechanical, structurally homogeneous augmentation taught the model a spurious surface cue (tense words → `Temporal`) rather than evidence-grounded reasoning.

### Stage 0.5 — Reduced learning rate and schedule

Lowering the learning rate by an order of magnitude (`5e-6`) and cutting the schedule (1 epoch) removed the over-training effect. This single change was the largest quality jump in the whole project (+0.11 macro F1).

- Development macro F1: **0.5397** (accuracy 0.6387).
- The recovery was driven mostly by `Entity` recall improving from 0.34 to 0.65.
- A separate evidence-ordering fix (sorting retrieved evidence by reranker score before truncation, so the highest-scoring chunk is never dropped by the character budget) turned out to be neutral at inference time (Δ ≈ −0.0016), i.e. correct but not the driver of the improvement.

Per-class development F1 for this run is reported in Section 2.

### Stage 1 — Sampling and class weighting

A smoke matrix (T0–T5) on a 500-example development subset compared augmentation volume, class weighting, sampling, focal loss, and explicit prompting. The winning configuration ("T3") combined:

- minimal, high-quality augmentation instead of large synthetic volume;
- a `WeightedRandomSampler` driven by effective-number class weights (`beta = 0.999`);
- the generic instruction prompt;
- a short, low-learning-rate schedule with early stopping.

This configuration reached development macro F1 ≈ **0.55** and a public macro F1 of **0.69**. Two lessons came out of it: (i) augmentation quality matters more than volume, and (ii) class weighting on its own was nearly inert and only became effective when paired with the sampler.

### Stage 2 — Final configuration

The final pipeline scaled up the evidence budget and the prompt, and added deterministic ensembling. Relative to the earlier stages it uses:

- long-context evidence (`MAX_SEQ_LENGTH = 10000`) with larger, section-aware chunks (`target = 6800`, `max = 9000`, `merge_min = 3000` characters);
- the boundary-aware `cot_lite v3` prompt (an ordered internal decision procedure with label-only output);
- QLoRA fine-tuning with `learning_rate = 5e-5`, 2 epochs, early stopping on evaluation loss, and best-checkpoint restore. The higher learning rate is kept in check by the shortened schedule and best-checkpoint selection rather than by the very low rate used in Stage 1;
- a fixed 3-seed greedy ensemble with majority vote.

This configuration reached macro F1 **0.7788**.

## 2. Per-Class Development Results

The table below is the per-class F1 breakdown from the Stage 0.5 development evaluation (development macro F1 ≈ 0.540, single-seed). It is the most complete per-class snapshot I recorded during development and is representative of the class-level difficulty ordering that persisted throughout the project. This is a development-split diagnostic and is distinct from the final ensemble's score of 0.7788.

| Class | Development F1 |
| --- | --- |
| Attribution | 0.6846 |
| Entity | 0.6517 |
| Number | 0.4120 |
| Overgeneralization | 0.7143 |
| Temporal | 0.2360 |

The ordering held across runs. The two majority-adjacent, well-anchored classes (`Overgeneralization`, `Attribution`) are easiest; `Entity` sits in the middle; and the two rare classes (`Number`, `Temporal`) are hardest. `Temporal`, the smallest class at roughly 2.3% of the data, is the weakest of all.

## 3. Prompt Variants

I evaluated several prompt designs:

- Generic zero-shot instruction, the baseline used for the Stage 1 winner.
- Explicit rules with a hard anti-flooding constraint, phrasing such as "ONLY label as `Temporal` if …". Under a short training budget this drove `Temporal` F1 to **0.00** and lowered macro F1 by about 0.06. The hard negative rule was too aggressive, so I abandoned it.
- Soft explicit rules, the same guidance expressed as positive framing without the "ONLY" negative constraint.
- Few-shot, one demonstration per class, selected automatically from cached training evidence, aimed specifically at the `Entity` vs `Attribution` boundary.
- `cot_lite` (final), a compact ordered decision procedure. The model internally answers a fixed sequence of questions (cited-source content → named entity → over-broad claim → wrong numeric value → wrong time/tense/modality) and then emits only the category name. The key idea is to classify by *which part of the review claim is unsupported*, which suppresses common false triggers such as predicting `Number` whenever a percentage appears or `Entity` whenever a method name appears.

## 4. Error-Mode Analysis

Error analysis on the development split (grouped by `(gold, prediction)` pairs) showed that the dominant failures are boundary confusions, not obvious factual mistakes.

The clearest signal was a skew in the prediction distribution:

| Class | Predicted % | Gold % | Δ |
| --- | --- | --- | --- |
| Attribution | 32.0 | 33.6 | −1.6 |
| Entity | 18.9 | 31.5 | **−12.6** (under-predicted) |
| Number | 3.1 | 4.3 | −1.2 |
| Overgeneralization | 32.9 | 28.4 | +4.5 |
| Temporal | 13.1 | 2.3 | **+10.9** (over-predicted) |

The `Entity` deficit (−12.6 pp) is almost exactly mirrored by the `Temporal` surplus (+10.9 pp): examples that should be labelled `Entity` were being pushed onto `Temporal` and `Overgeneralization`. The core problem was therefore low `Entity` recall, not `Temporal` per se.

Top confusion pairs:

- `Entity → Attribution`: 165 (largest single confusion; the two share a fuzzy boundary because a claim can be about a named object *and* about what a cited source says).
- `Entity → Overgeneralization`: 121.
- `Attribution → Temporal`: 94.
- `Attribution → Entity`: 89 (the confusion is bidirectional).
- `Entity → Temporal`: 72.

`Temporal` was also acting as a fallback class. With predicted-`Temporal` precision at 0.06 in the early run, only about 30% of the `Temporal` false positives actually contained tense words. Inspecting misclassified samples turned up long sentences discussing method or limitations with no temporal element at all: the model was using `Temporal` as a catch-all for hard inputs rather than reasoning about time or modality. That is why I rejected mechanical tense-flip augmentation (which reinforces the tense-word cue) in favour of quality-controlled augmentation and sampler-based re-balancing.

The residual error modes in the final configuration are the same boundary confusions, chiefly `Entity` vs `Attribution`, `Overgeneralization` vs `Entity`, and `Attribution` vs `Overgeneralization`, which is expected given that many review sentences bundle a named object, a citation-like claim, and a broad conclusion into one sentence.

## 5. Implementation Notes

Two low-level details were required to make QLoRA fine-tuning of the instruction-tuned model train at all. Both produced the same failure signature, all label tokens masked to `-100` and loss becoming `NaN`, but for different reasons.

### 5.1 The completion-only collator needs a token-id response template

`DataCollatorForCompletionOnlyLM` masks everything up to a *response template* so that loss is applied only to the assistant answer span. With the chat template of the instruction-tuned model, passing the response template as a **string** does not work: the string is tokenized independently and does not align with the token boundaries produced by the chat template, so the template is never found and every label is masked, driving the loss to `NaN`.

The fix is to build the response template as a **token-id list** taken from the chat template itself:

```python
_dummy = [{"role": "user", "content": "x"}]
_user_only_ids = tokenizer.apply_chat_template(_dummy, tokenize=True, add_generation_prompt=True)
response_template_ids = _user_only_ids[-3:]
collator = DataCollatorForCompletionOnlyLM(response_template=response_template_ids, tokenizer=tokenizer)
```

Because the template ids come from the same tokenizer path as the training sequences, the mask boundary is guaranteed to align with the start of the assistant turn.

### 5.2 Sequence length must be set on `SFTConfig`, not the trainer

Recent TRL releases (0.16 and later; this project pins 0.19.1) moved sequence-length control out of the trainer constructor and into the config object. The legacy `SFTTrainer(max_seq_length=...)` argument is now **silently ignored**. If you use it, TRL falls back to its default length (1024 tokens), which truncates the long evidence-plus-prompt inputs from the left and cuts off the assistant answer span entirely, again masking all labels and yielding `NaN` evaluation loss.

The correct pattern is to set the length on the config:

```python
training_args = SFTConfig(
    output_dir=str(output_dir),
    max_length=MAX_SEQ_LENGTH,   # required on SFTConfig; SFTTrainer(max_seq_length=...) is ignored
    ...
)
```

With `MAX_SEQ_LENGTH = 10000` this matters: the long-context configuration only works if the retrieved evidence and the boundary-aware prompt survive tokenization intact.
