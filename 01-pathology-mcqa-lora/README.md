# Pathology Multiple-Choice QA with Llama-3.2-1B + LoRA

A parameter-efficient fine-tuning pipeline for medical pathology multiple-choice question answering (MCQA). Given a question stem and four options (A/B/C/D), the model learns to emit a single answer letter under a strict output constraint. I adapt `unsloth/Llama-3.2-1B-Instruct` with 4-bit quantization and LoRA, and stack several tricks on top: few-shot prompting, distractor-replacement data augmentation, completion-only supervised fine-tuning (SFT), a two-stage training schedule with hard-example mining, and majority-vote inference. On an internal 10% hold-out split the pipeline reaches 74.86% accuracy, up from 71.11% for a single-stage baseline. Unlabeled benchmark predictions are produced for scoring by an external evaluation server.

## Task

Answer domain-specific pathology MCQs. Each item is a free-text question plus exactly four candidate options; the target is the index of the single correct option, mapped to a letter (`0/1/2/3` → `A/B/C/D`). The model must return only the letter, with no explanation or punctuation. This turns generation into a constrained single-token classification problem while still using an instruction-tuned decoder.

## Method

Everything below lives in [`main.py`](./main.py).

The base model is `unsloth/Llama-3.2-1B-Instruct`, loaded in 4-bit (`load_in_4bit = True`) via Unsloth's `FastLanguageModel`, with `max_seq_length = 1024`. That keeps the memory footprint small enough for a single consumer or Colab GPU.

For LoRA I use rank `r = 256`, `lora_alpha = 512`, `lora_dropout = 0.03`, `bias = "none"`, and gradient checkpointing in Unsloth mode. The target modules are `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, i.e. all attention and MLP projections. Setting `modules_to_save = ["embed_tokens", "lm_head"]` means the input/output embeddings are additionally trained in full precision.

The prompt is a fixed few-shot template. It frames the model as a board-certified pathology expert, spells out the format rules ("output ONLY the single correct letter A, B, C, or D"), and prepends six in-context demonstration items before the current question. The template ends at `[Answer]:` so the model only has to complete the letter.

Data augmentation works by distractor replacement. I first build a global option pool from all unique option strings in the training split. For each augmented example, I keep the correct option, resample the three distractors at random from the pool, reshuffle the options, and recompute the answer index accordingly. Concatenating the augmented set with the original data roughly doubles the number of training samples and cuts down positional and answer-letter bias.

Training uses a completion-only SFT loss: `SFTTrainer` with `DataCollatorForCompletionOnlyLM` and `response_template = "[Answer]:\n"`, so cross-entropy is computed only over the answer token(s) following the prompt, not over the long, shared prompt context.

Training runs in two stages with hard-example mining. After stage 1, I run the model in inference mode (greedy, `do_sample=False`) over the original training split and collect the misclassified items as hard examples. Stage 2 upsamples those hard examples ×2 and adds an anti-forgetting buffer of correctly answered ("easy") examples, sampled at up to 3× the number of hard examples. Stage 2 retrains at a deliberately conservative learning rate to fix errors without triggering catastrophic forgetting.

Inference on the unlabeled benchmark uses majority voting. The model draws multiple stochastic samples per question via temperature sampling (`do_sample=True`, `num_return_sequences`), parses `A/B/C/D` from each, and picks the most-voted letter, which reduces single-sample variance.

### Key training configuration


| Stage                          | Batch × grad-accum | Epochs | LR   | Scheduler / notes                                                                                                          |
| ------------------------------ | ------------------- | ------ | ---- | -------------------------------------------------------------------------------------------------------------------------- |
| Stage 1 (SFT)                  | 8 × 16             | 2      | 3e-5 | cosine,`adamw_8bit`, warmup 20 steps, weight decay 0.05, max-grad-norm 0.3, `neftune_noise_alpha = 5`, eval every 20 steps |
| Stage 2 (hard-example retrain) | 2 × 4              | 2      | 5e-7 | warmup ratio 0.1,`adamw_8bit`                                                                                              |

Inference decoding uses `max_new_tokens = 5` (a single answer letter is enough) and decodes only the newly generated tokens, so the regex parser never matches answers embedded in the few-shot examples. A fallback letter is used when no valid letter is produced.

## Data

Two CSV files under [`dataset/`](./dataset), sharing the columns `question_id, question, opa, opb, opc, opd` (the labeled file additionally has `ans`, an integer `0/1/2/3`).


| File                                               | Role                                                         | Rows (excl. header) |
| -------------------------------------------------- | ------------------------------------------------------------ | ------------------- |
| [`dataset/dataset.csv`](./dataset/dataset.csv)     | Labeled data for training / internal evaluation              | 9,158               |
| [`dataset/benchmark.csv`](./dataset/benchmark.csv) | Unlabeled items; predictions scored by the evaluation server | 907                 |

I split the labeled data 80/10/10 with fixed seeds (`train_test_split`, `random_state=42`), giving 7,326 train / 916 validation / 916 test. After distractor-replacement augmentation the training set grows to 14,652 examples. The validation split drives periodic eval-loss monitoring during SFT; the 916-example test split is the reported hold-out.

## Results


| Configuration                                             | Hold-out accuracy |
| --------------------------------------------------------- | ----------------- |
| Single-stage baseline (reported)                          | 71.11%            |
| Two-stage + augmentation + hard-example mining (reported) | **74.86%**        |

The repository ships the pipeline and data but no run artifacts (logs, checkpoints, metric dumps). Running `main.py` end-to-end regenerates the accuracy print and the diagnostic plots and reports listed below.

## Repository layout

```text
01-pathology-mcqa-lora/
├── dataset/
│   ├── dataset.csv        # 9,158 labeled pathology MCQs
│   └── benchmark.csv      # 907 unlabeled items for external scoring
├── main.py                # end-to-end pipeline (data → SFT → mining → stage 2 → inference)
├── requirements.txt
└── README.md
```

Running the pipeline also creates a `fine_tune_4/` output directory containing:

- `submission.csv` — benchmark predictions (`question_id, ans`)
- `val_error_report.csv` — every misclassified hold-out item with raw output, parsed prediction, ground truth, and full question/options
- `plots/answer_distribution.png`, `plots/training_metrics.png`, `plots/val_metrics.png`

## Reproduction

You need a CUDA GPU (Unsloth + 4-bit `bitsandbytes`); the script targets a Linux + CUDA or Colab-style environment.

1. Install dependencies (see [`requirements.txt`](./requirements.txt): Unsloth, `trl==0.19.1`, `xformers`, `peft`, `accelerate`, `bitsandbytes`, plus pandas / numpy / matplotlib / seaborn / scikit-learn / tqdm):

   ```bash
   pip install -r requirements.txt
   ```
2. Run the pipeline from the project folder:

   ```bash
   python main.py
   ```

   Execution order: load model/tokenizer → split and augment data → stage 1 SFT → hold-out evaluation + error report → hard-example mining → stage 2 retraining → majority-vote benchmark inference → write `submission.csv`.
3. Configurable paths sit at the top of [`main.py`](./main.py): `dataset_path`, `benchmark_path`, `dir_path`, and `try_name` (the output subdirectory, default `fine_tune_4`).

## Error analysis and diagnostics

The pipeline emits several artifacts for inspection:

- Answer-distribution plots for the train/validation/test splits, to check for answer-letter imbalance.
- Training curves: training/validation loss and the learning-rate schedule over steps.
- A confusion matrix over `{A, B, C, D}` plus a true-vs-predicted answer-count bar chart on the hold-out split.
- `val_error_report.csv`, a per-item dump of every hold-out miss, for qualitative failure analysis.
