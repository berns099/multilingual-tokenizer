# Midterm status

CSCI 544, Group 9. Measuring and repairing tokenization premiums on `Qwen/Qwen3-0.6B`. Headline metric: paired median tokens vs English on the same FLORES+ sentence.

---

## What has been completed

### Survey (done, committed)

Sixteen FLORES+ `devtest` languages × three byte-level BPE tokenizers (Qwen3-0.6B, Llama-3.2-1B, GPT-4o). Sentence-level parquet, not averages. Failure mode is `script-uncovered` if ≥10% of tokens are character fragments, else `poor-merges`.

Qwen headline: Telugu **7.04×** / 81% fragments; Armenian **5.25×** / 0.18% fragments; Shan 10.5× ruled out (no text). GPT-4o already does Telugu at ~1.9×, so Telugu is not inherently expensive.

### Target choice (done)

Telugu is the primary target (uncovered). Armenian is the contrast / backup (poor-merges). Same pipeline, different expected first merges. Documented in `.contexts/target-langs.md`.

### Continued BPE (done, both languages)

`src/tokpremium/vocab/continue_bpe.py` appends merges onto Qwen’s existing list. Old token ids stay put. Pure-ASCII merges are refused, so English encoding is bit-identical (`eng_token_ratio = 1.0`). Three pre-tokenizers: `shipped`, `keep_marks_target` (combining marks of the target script only), `keep_marks` (all marks, comparison only).

Sweep 0 / 1k / 2k / 4k new tokens. FLORES `devtest` never used to learn merges. Metrics reused from the survey (`measure.py`). Side effects of the pre-tokenizer change measured on **every** FLORES+ language (`side_effects.py`).

Tokenizer-only results on FLORES+ `devtest` (`results/vocab/summary.csv`):

| Language | Pre-tokenizer | +tokens | Premium | Subchar | Net cost vs stock |
|---|---|---|---|---|---|
| Telugu | shipped | 0 | 7.04 | 0.81 | 1.00 |
| Telugu | shipped | 1024 | 2.58 | 0.005 | 0.37 |
| Telugu | shipped | 4096 | 2.46 | ~0 | 0.35 |
| Telugu | keep_marks_target | 4096 | **1.45** | 0.009 | **0.21** |
| Armenian | shipped | 0 | 5.25 | 0.002 | 1.00 |
| Armenian | shipped | 4096 | **1.46** | 0 | **0.28** |

English and Chinese controls do not move. Round-trip decode stays 1.0. Armenian is identical under all three pre-tokenizers (characters were already in vocab). Telugu **plateaus under Qwen’s shipped regex**: +2k and +4k barely beat +1k. Qwen’s `\p{L}+` splits at vowel signs, so no merge can span a Telugu akshara. `keep_marks_target` fixes that for Telugu script only; Thai, Arabic, English, etc. stay token-identical. Global `keep_marks` is **not** in-place: with zero new merges it already retokenizes Thai (70k → 40k tokens) and Arabic.

### Embedding init + Stage 1 (code done; Armenian run done)

Mean-init of new rows from the old-tokenizer decomposition (`init_embeddings.py`). Stage 1 trains **only new embedding rows**; body and old rows frozen (`train/stage1.py`). Matched-compute baseline: same Telugu/Armenian documents, **original** tokenizer, same token budget (`train/baseline.py`). Quality is bits-per-byte, not perplexity. Generation is scored with a 4-gram repetition rate because MCQ can look fine while a model loops.

Armenian +4096, shipped, FLORES `dev` (`results/vocab/hye_Armn/eval_flores_dev.json`):

| Arm | Target BPB | English BPB | Target tokens | Target repetition |
|---|---|---|---|---|
| Stock Qwen | 1.54 | 1.26 | 139k | 0.43 |
| Stage 1 (new rows) | **1.24** | **1.26** (flat) | **39k** | 0.54 |
| Matched baseline | 1.24 | **1.33** (worse) | 139k | **0.19** |

Stage 1 gets the same Armenian BPB drop as “just train on Armenian” but keeps English BPB and uses ~3.5× fewer tokens. Generation on Armenian still loops; English generation is unchanged (old rows frozen). Resume/crash-safe training is implemented and tested.

### Tests

Survey metrics/aggregates, continue-BPE invariants (old merges are a prefix, English encoding unchanged, ASCII refusal, mark-scoped regex), mean-init, freeze-old-rows, resume.

---

## What is left before completion

1. **Telugu Stage 1 + matched baseline + FLORES `dev` eval.** Tokenizer-only work is done; the model-side run that exists is Armenian. Telugu is still the primary claim (uncovered script). Train `keep_marks_target` +4096, not `shipped` — shipped already plateaued.

2. **Stage 2.** Planned in `configs/vocab.yaml`, not written. Unfreeze the body on a target-language **plus English** mix. Liquid’s ablation: English-only CPT collapses generation while MCQ holds. Until Stage 2, we cannot say the new tokens are integrated into the model, only that new rows can be trained.

3. **Generation quality.** Armenian Stage 1 improved BPB but **raised** target repetition (0.43 → 0.54), including digit loops. Need Stage 2 and/or a longer Stage 1 before claiming the model is usable, not just cheaper.

4. **Pick a final Telugu tokenizer and lock it.** `keep_marks_target` is the training candidate. `keep_marks` is a comparison condition only (it is a silent tokenizer replacement for 39 languages). Report both in the talk; ship one.

5. **Write the midterm/final story from committed tables.** Survey figures, `summary.csv`, side-effects CSV, Armenian `eval_flores_dev.json`. Do not re-run the survey.

6. **Optional if time:** Armenian Stage 2; a second uncovered language is **not** needed (do not add Tamil). A real downstream set (Belebele / IndicXTREME) is nicer than BPB alone but is not required to finish the tokenizer claim.

7. **Hygiene, not science:** `vocabExtension-plan.md` still says “outline only”; README is still gitignored.

---

## How this differs from “continue BPE, then train embeddings”

The papers in that family are Liquid AI’s in-place expansion (Smith et al., 2026, arXiv:2607.15232), concurrent continued-BPE toolkits (Purason et al., 2026), language-specific Llama unions (e.g. Chinese-LLaMA), ReTok-style embedding-only recovery, and Churchill & Skiena (2026, arXiv:2601.13328), who add character tokens with **derived** embeddings and **no** training.

We use their merge-continuation and mean-init. The project is not a reimplementation of that recipe. The differences:

**We split the failure, then apply the same repair to both.** Prior work ranks languages by fertility and extends the worst ones. We show two languages can share a 5–7× premium for opposite reasons. Telugu is spelled in bytes (81% fragments). Armenian’s characters are already in Qwen; the merges are just short (0.18% fragments). Continuation behaves differently: Armenian `shipped` +4k reaches 1.46× and is insensitive to the pre-tokenizer. Telugu `shipped` +4k stalls at 2.46×. That stall is the result, not a hyperparameter miss.

**We treat the pre-tokenizer as part of the tokenizer, not as given.** Continued BPE only merges pieces the splitter already emitted. Qwen’s letter class is `\p{L}+`, which drops Brahmic vowel signs, so a Telugu word is chopped before BPE runs. Liquid / Purason continue merges under the shipped splitter. We measure that ceiling, then add `keep_marks_target`: only Telugu-block marks stay inside words. Every other FLORES+ language is token-identical to stock Qwen. Global `keep_marks` (GPT-4o-style) looks better on Telugu but is a different intervention — it retokenizes Thai by 43% with **no new merges**. An “in-place” paper that patches `\p{M}` globally is no longer in-place. That measurement is `pretokenizer_side_effects.csv`.

**We pin English by construction, not by mixing English into BPE.** The usual trick is a 10% English slice so new merges do not steal Latin subwords. We refuse any merge whose result is pure ASCII. `eng_token_ratio` is exactly 1.0 at every sweep point. Old ids are appended-to, not remapped.

**We evaluate the gap those papers left open.** Churchill & Skiena stop at “hidden states look similar” with a frozen model and no downstream number. Liquid reports production-scale quality recovery (600B + 400B tokens) on one family. We do four things they do not combine:

- paired FLORES premium (same sentence, not tokens-per-word);
- bits-per-byte on **both** the target and English (perplexity is illegal across vocabs);
- `net_cost_ratio` so +4k embedding rows cannot be sold as a free win;
- a **matched-compute baseline** (same documents, old tokenizer, same token budget) plus a generation/repetition check.

The baseline is what makes Stage 1 interpretable. On Armenian, training the stock model on the same FineWeb slice matches our target BPB but **hurts English BPB** (1.26 → 1.33) and still pays 139k tokens. Stage 1 holds English BPB at 1.26 and compresses to 39k tokens. That comparison is not in a “we continued BPE and finetuned embeddings” writeup that only reports target-language loss.

**We keep Liquid’s negative findings as constraints, at course scale.** Stage 1 does not train old rows (full-embedding + frozen body broke their generation). Stage 2, when written, must mix the target language with English (English-only CPT also broke generation while MMLU looked fine). We are not claiming a 128k production tokenizer. We are claiming a measured repair of two failure modes, including the case where continued BPE alone is the wrong first step.
