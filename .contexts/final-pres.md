# Final status

CSCI 544, Group 9. Measuring and repairing tokenization premiums on `Qwen/Qwen3-0.6B`. Headline metric is still the paired median token count versus English on the same FLORES+ sentence. The model half is scored in bits per byte, on the target language and on English together, because perplexity is not comparable across vocabularies.

The midterm (`midterm-pres.md`) is the survey, the continued-BPE sweep, and one Armenian Stage 1 run. The Armenian tables below are what `main` holds at `cc08bc0` (30 Nov 2026). Telugu, the uncovered-script target, was trained after that, on branch `leo/telugu-adaptation` at commit `a7ee94b` (28 Nov, @LO). That commit is not in this clone. Those numbers are from `.contexts/TeluguRunResults.md`.

---

## What the project is

Sixteen FLORES+ `devtest` languages, three byte-level BPE tokenizers (Qwen3-0.6B, Llama-3.2-1B, GPT-4o). A language is `script-uncovered` when at least 10% of tokens are character fragments, and `poor-merges` otherwise. Qwen’s two training languages fail for opposite reasons and at similar premiums: Telugu **7.04×** with **81%** fragments, Armenian **5.25×** with **0.18%** fragments. Shan at 10.5× was ruled out for lack of text. GPT-4o already tokenizes Telugu at 1.93×, so the premium is the tokenizer’s, not the language’s.

Repair is append-only continued BPE. Old token ids stay put. A merge whose result is pure ASCII is refused, so English encoding stays bit-identical (`eng_token_ratio = 1.0` at every sweep point). New embedding rows are the mean of the pieces they replace. Stage 1 trains only those new rows; the body and the old rows stay frozen. Stage 2 unfreezes the body on a target-plus-English mix. The comparison arm reads the same documents with the original tokenizer.

---

## What changed since the midterm

The midterm left seven items. Status against the committed tree:

| Midterm item | Now |
|---|---|
| Telugu Stage 1, matched baseline, FLORES `dev` | Done, and Stage 2 with it. +4,096 tokens, new-row Stage 1, then a body-unfrozen Stage 2 and an original-tokenizer baseline on the same 2M-token, 25% English-replay budget. Source: `.contexts/TeluguRunResults.md`. The FLORES token ratio, 38,931 / 185,113 = 0.21, matches `keep_marks_target` +4,096 in `results/vocab/summary.csv` (0.210). The shipped +4,096 ratio is 0.35. The writeup does not name the pretokenizer. |
| Stage 2 | Written (`src/tokpremium/train/stage2.py`, 25 Nov) and run for Armenian on CARC. Body unfrozen, learning rate 2e-5, 2M tokens, 25% English replay. A matched baseline uses the same flags on the original tokenizer. Results: `results/vocab/hye_Armn/eval_stage2.json`. |
| Generation quality | Still the open scientific gap, now on both languages. Stage 2 lowers bits per byte and leaves token 4-gram repetition high. The original-tokenizer baseline, trained on the same mix, repeats less and pays about 4–5× more tokens. Telugu has a 100-prompt measurement; the CARC Armenian Stage 2 file has five prompts. |
| Lock a Telugu tokenizer | Recommendation is unchanged: train `keep_marks_target` +4096, and keep global `keep_marks` as a comparison. A follow-up study (21 Oct) shows the shipped-regex ceiling on Tamil and on Llama’s Telugu, and shows that Amharic, whose vowels are not combining marks, has no such ceiling. |
| Story from committed tables | This file. The survey was not re-run. |
| Armenian Stage 2; Belebele | Done for both languages. Belebele is 900 questions, chance 0.25, scored two ways. Armenian has an October run, the CARC Stage 2 run, and the RTX 3080 matched rerun. Telugu has one run, in the context note. |
| Hygiene | `.contexts/vocabExtension-plan.md` still opens with “Outline only.” There is no root README. |

Work that did not exist at the midterm, beyond those seven items:

- **Vowel-sign study and unreachable-token audit** (`src/tokpremium/vocab/audit.py`, `study_figures.py`). Tamil and Amharic on Qwen; Telugu on Llama 3.2. Figures in `results/vocab_study/figures/`.
- **Belebele scoring** (`evaluate_belebele.py`) with two rules, plus paired McNemar tests (`scripts/belebele_stats.py`). The two rules agree on only 44–63% of questions, and they do not rank the arms the same way.
- **Prefill benchmark** (`benchmark_inference.py`): 100 FLORES `dev` sentences, batch 1, bfloat16. Run on MPS, on CARC CUDA, and on an RTX 3080.
- **Reproducible corpora** (`data/prepare.py`): deterministic train/held-out split, English probe and English replay kept as different files, FLORES lines removed from training, duplicate lines dropped before the split.
- **Matched rerun** (16–30 Nov), the controlled comparison the midterm feedback asked for. Eight Armenian arms, one RTX 3080, commit `f376b71`, seed 0, batch 16×256, sequential order. Every arm at 1e-3 and 1e-4. Learning rate is chosen on held-out Armenian text, never on FLORES or Belebele. Tables in `results/armenian_matched/`.
- **Provenance.** Each eval records the checkpoint path, vocab size, parameter count, git commit, and sha256 of the weights. After merging CARC into the matched branch, 21 checks on stock, the untrained extended model, and `hye_stage1_new_lr1e-3` matched the 3080 numbers exactly (`verify_merged_code.json`).

---

## Which numbers are which

The Armenian runs are different checkpoints. A slide should name the run.

| Run | When | What it is | Where |
|---|---|---|---|
| Midterm Stage 1 | 19 Oct | New rows only, original-tokenizer baseline, 5 generation prompts | `results/vocab/hye_Armn/eval_flores_dev.json` |
| October re-score | 22 Oct | Same family of checkpoints, 100 prompts, first Belebele, MPS prefill | `results/eval_flores_dev.json`, `results/belebele.json`, `results/inference_benchmark.json` |
| CARC Stage 2 | 27 Nov | Retrained Stage 1, then Stage 2 and a full-model baseline with 25% English replay. 5 prompts. CUDA. | `results/vocab/hye_Armn/eval_stage2.json`, `results/belebele_hye_Armn_stage2.json`, `results/inference_hye_Armn_stage2.json` |
| RTX 3080 matched | 27–30 Nov | Stage 1 only. New rows vs whole embedding vs original tokenizer, two learning rates, matched tokens and matched text. | `results/armenian_matched/` |
| Telugu adaptation | 28 Nov | Stage 1, Stage 2, and an original-tokenizer baseline. 100 generation prompts. MPS prefill. Commit `a7ee94b`, not in this clone. | `.contexts/TeluguRunResults.md` |

The midterm table (Armenian BPB 1.54 → 1.24, English flat at 1.26, 139k → 39k tokens, repetition 0.43 → 0.54) is the 19 Oct file. Later Armenian files move those numbers by a few hundredths because the checkpoint and the prompt count changed. Use the 3080 table for the Armenian Stage 1 claim, the CARC table for the Armenian Stage 2 claim, and the Telugu section for the uncovered-script model. Stock FLORES English is 1.259 in both languages. Stock target BPB is not comparable across languages: Telugu starts at 1.14, Armenian at 1.54.

---

## Tokenizer results (unchanged, still the first claim)

From `results/vocab/summary.csv`. FLORES+ `devtest`, paired median premium. Net cost is token ratio times the cost of the larger embedding.

| Language | Pre-tokenizer | +tokens | Premium | Subchar | Net cost |
|---|---|---|---|---|---|
| Telugu | shipped | 0 | 7.04 | 0.81 | 1.00 |
| Telugu | shipped | 1024 | 2.58 | 0.005 | 0.37 |
| Telugu | shipped | 4096 | 2.46 | ~0 | 0.35 |
| Telugu | keep_marks_target | 4096 | **1.45** | 0.009 | **0.21** |
| Armenian | shipped | 0 | 5.25 | 0.002 | 1.00 |
| Armenian | shipped | 4096 | **1.46** | 0 | **0.28** |

English token ratio is 1.0 everywhere. Chinese premium stays 0.96. Round-trip decode stays 1.0. Armenian is identical under all three pre-tokenizers. Telugu under Qwen’s shipped `\p{L}+` regex plateaus: +4k barely beats +1k, because vowel signs are cut off before BPE runs. `keep_marks_target` keeps Telugu-block marks inside words.

Side effects, zero new merges (`results/vocab/pretokenizer_side_effects.csv`, 880 rows):

- `keep_marks_target` aimed at Telugu changes Telugu by 4 tokens in 193,169 and no other FLORES+ language.
- `keep_marks_target` aimed at Armenian changes nothing.
- Global `keep_marks` changes 33 languages. Thai goes from 70,202 tokens to 40,017 (**−43%**) with no new merges. Arabic moves by under 1%.

+4096 tokens raises Qwen’s vocab from 151,669 to 155,765 and the parameter count from 596.0M to 600.0M, about **0.7%**. The embedding-cost factor in the table is 1.025; the per-token compute factor is 1.007.

---

## Vowel-sign ceiling, beyond Telugu

Same continued-BPE pipeline, other scripts and one other model. `results/vocab_study/qwen/summary.csv`, `results/vocab_study/llama/summary.csv`.

| Model | Language | Why it is here | Shipped +0 | Shipped +4k | keep_marks_target +4k |
|---|---|---|---|---|---|
| Qwen3 | Telugu | vowels are combining marks | 7.04 | 2.46 | **1.45** |
| Qwen3 | Tamil | same Brahmic pattern | 6.20 | 2.68 | **1.41** |
| Qwen3 | Amharic | uncovered script, vowels written inside the letter | 4.07 | **1.38** | **1.38** (identical) |
| Llama 3.2 | Telugu | same ceiling on another tokenizer | 8.28 | 2.47 | **1.47** |

Tamil repeats Telugu: fragments collapse by +1k, and the premium then stalls near 2.7× until the regex keeps vowel signs. Amharic has no combining vowel signs, and the two pre-tokenizers print the same premium at every budget. Llama’s Telugu starts higher (98% fragments) and stalls in the same place under the shipped regex.

Unreachable vocabulary (`results/vocab_study/unreachable_tokens.csv`). A token is unreachable when encoding its own text does not yield that token. Qwen has 1,661 tokens cut apart by its split regex, out of 151,643 model-vocab entries. **1,578 of those are Thai**, and all 1,578 encode as themselves once combining marks stay inside words. That is the mechanism behind the 43% Thai drop: the rows are already in the matrix, and the shipped regex never emits them. Llama and GPT-4 have essentially none of these. GPT-4o has 12.

---

## Stage 1, controlled rerun (RTX 3080)

The run to cite for “new rows versus just training.” Eight arms, one machine. Held-out Armenian bits per byte picks the learning rate; FLORES and Belebele are reported for every arm, including the ones that were not chosen.

Training budget (`training_summary.csv`). The extended tokenizer packs the same Armenian file into fewer tokens, so 2M tokens is 13.1 MB of text for an extended model and 3.7 MB for the original tokenizer. The `_text` arms read the same 13.1 MB, which costs the original tokenizer 7.0M tokens.

Held-out BPB is the selection metric (first 100 held-out documents). FLORES `dev` is the number to put on a slide.

| Arm | Vocab | Rows trained | LR | Text read | Held-out hy / en after | FLORES hy / en | Belebele (sum log-prob) |
|---|---|---|---|---|---|---|---|
| Stock Qwen | original | — | — | — | 1.44 / 1.26 | **1.54 / 1.26** | **280/900 = 31.1%** |
| Stage 1, new rows | +4096 | new only | **1e-3** | 13.1 MB (2M tok) | 1.89 → **1.13** / 1.26 → **1.26** | **1.22 / 1.26** | 243/900 = 27.0% |
| Stage 1, new rows | +4096 | new only | 1e-4 | 13.1 MB | 1.89 → 1.43 / 1.26 → 1.26 | 1.49 / 1.26 | 241/900 = 26.8% |
| Stage 1, whole embedding | +4096 | all rows | **1e-3** | 13.1 MB | 1.89 → **1.03** / 1.26 → **1.95** | **1.07 / 1.95** | 256/900 = 28.4% |
| Stage 1, whole embedding | +4096 | all rows | 1e-4 | 13.1 MB | 1.89 → 1.32 / 1.26 → 1.34 | 1.37 / 1.34 | 245/900 = 27.2% |
| Baseline, matched tokens | original | all rows | **1e-3** | 3.7 MB (2M tok) | 1.44 → **1.13** / 1.26 → **1.95** | **1.15 / 1.95** | 263/900 = 29.2% |
| Baseline, matched tokens | original | all rows | 1e-4 | 3.7 MB | 1.44 → 1.16 / 1.26 → 1.31 | 1.23 / 1.31 | 272/900 = 30.2% |
| Baseline, matched text | original | all rows | 1e-3 | 13.1 MB (7.0M tok) | 1.44 → 1.10 / 1.26 → **2.32** | 1.14 / 2.32 | 276/900 = 30.7% |
| Baseline, matched text | original | all rows | 1e-4 | 13.1 MB | 1.44 → 1.11 / 1.26 → 1.41 | 1.16 / 1.41 | 268/900 = 29.8% |

Bold learning rates are the ones chosen on held-out Armenian. Both matched-text baselines are marked chosen in the CSV because that arm was specified as “the extra baseline,” at both rates.

Reading the chosen rows:

- New rows at 1e-3 take Armenian FLORES from 1.54 to **1.22** and leave English at **1.26**. Token count on the 100-sentence prefill set is 15,094 → 4,442 (**0.29×**).
- Training the whole embedding, on either tokenizer, reaches a lower Armenian BPB and moves English from 1.26 into the 1.3–2.3 range. The 1e-3 whole-embedding arms roughly double English BPB.
- Matched text is the stricter baseline: same bytes as the new-row arm. It matches the Armenian gain and still costs English, and it spends 7.0M tokens to do it.
- Before any training, the extended model is worse on held-out Armenian (1.89 versus stock 1.44). Mean-init is not a free quality improvement. The gain appears after the new rows are trained.
- Each 2M-token arm took about **0.15 GPU-hours** on the 3080. The 7M-token matched-text arms took about **0.51 hours**.

Belebele on this run sits at or below stock for every trained arm. New-row Stage 1 is the furthest below (27.0% versus 31.1% on summed log-prob). Per-byte scoring is lower still (new-row 1e-3: 218/900 = 24.2%; stock 272/900 = 30.2%). The two rules agree on 43% of questions for that arm and on 63% for stock.

Generation on this run is 5 prompts, which is too few to quote as a rate. The October file with 100 prompts is the one to cite for repetition: see below.

Prefill, same 100 sentences, bfloat16, batch 1, 3080 (`inference_benchmark.json`): new-row Stage 1 takes **0.92×** the wall clock of stock and delivers **1.08×** the bytes per second. The original-tokenizer arms sit at 1.00×, as they must.

---

## Stage 2 (CARC, 27 Nov)

`carc_armenian_stage2.sbatch`. Continues from a Stage 1 checkpoint. Trainable: the whole model. Budget: 2M tokens, seed 0, learning rate 2e-5 (the Stage 1 default of 1e-3 is for fresh rows). Replay: 25% English, from a file that is not the English probe. The baseline unfreezes the original model on that same mix. FLORES `dev`, 5 greedy prompts (`eval_stage2.json`).

| Arm | Armenian BPB | English BPB | Armenian tokens | Repetition (5 prompts) | Belebele sum | Belebele per byte |
|---|---|---|---|---|---|---|
| Stock | 1.54 | 1.26 | 139,222 | 0.46 | 279/900 = 31.0% | 271/900 = 30.1% |
| Stage 1 | **1.23** | **1.26** | **39,009** | 0.46 | 263/900 = 29.2% | 229/900 = 25.4% |
| Stage 2 | **1.03** | **1.15** | **39,009** | 0.52 | 267/900 = 29.7% | 221/900 = 24.6% |
| Baseline, body unfrozen, same replay | **1.02** | **1.14** | 139,222 | **0.21** | 282/900 = 31.3% | 267/900 = 29.7% |

Stage 2 does what Stage 1 could not: Armenian BPB falls further, and English BPB falls too (1.26 → 1.15). The matched baseline falls just as far on both languages (1.02 and 1.14) and still spends 139k tokens. The English drop is shared by the arm that has no new tokens, so it belongs to the replay mix and the unfrozen body.

Generation is the split. Stage 2’s five Armenian continuations include an immediate end-of-text, a repeated phrase, and two digit runs; mean 4-gram repetition 0.52, max 0.93. The baseline’s mean is 0.21 and its worst prompt is 0.37. English generation looks calm for both Stage 2 (0.03) and the baseline (0.02). Five prompts is a demonstration, not a rate. The October 100-prompt file is the better repetition number, and it is Stage 1 only: stock 0.50, Stage 1 **0.67**, baseline 0.21 (`results/eval_flores_dev.json`).

Belebele, exact McNemar on the 900 paired questions (`scripts/belebele_stats.py` on `results/belebele_hye_Armn_stage2.json`):

| Contrast | Summed log-prob | Per byte |
|---|---|---|
| Stage 1 vs stock | −1.8 pt, p = 0.29 | **−4.7 pt, p = 0.006** |
| Stage 2 vs stock | −1.3 pt, p = 0.45 | **−5.6 pt, p = 0.0006** |
| Stage 2 vs Stage 1 | +0.4 pt, p = 0.75 | −0.9 pt, p = 0.52 |
| Baseline vs stock | +0.3 pt, p = 0.85 | −0.4 pt, p = 0.78 |

On the file’s primary metric (summed log-prob), no arm differs from stock. On log-prob per byte, Stage 1 and Stage 2 are worse than stock, and Stage 2 does not repair Stage 1. The October Belebele file had told a sharper version of the summed-log-prob drop (Stage 1 28.2% vs stock 31.4%, the comparison cited in the Stage 2 docstring). That drop is not significant on the CARC retrain. Report the CARC table, and say that the two scoring rules disagree.

Prefill on the CARC GPU (`inference_hye_Armn_stage2.json`): Stage 2 uses 0.29× the tokens and **1.00×** the wall clock (2.27 s vs 2.27 s for 100 sentences). Bytes per second do not move. The October MPS run of Stage 1 had shown 0.48× the wall clock and 2.06× the bytes per second (`results/inference_benchmark.json`). Token savings show up in the bill and in the FLORES token count on every machine. They show up in latency on the laptop GPU and barely, or not at all, on these two CUDA runs at batch 1.

---

## Telugu model run (28 Nov)

`.contexts/TeluguRunResults.md`. Branch `leo/telugu-adaptation`, commit `a7ee94b`. Not on `main`, and not in this clone, so these figures are from that note rather than a file under `results/`.

Same recipe as the Armenian CARC Stage 2. +4,096 tokens. Stage 1 trains only the new rows. Stage 2 unfreezes the body from that checkpoint. The baseline unfreezes the original tokenizer. Stage 2 and the baseline each ran 488 steps, batch 16 × 256, learning rate 2e-5, seed 0, 25% English replay. That is a 2.0M token budget (488 × 16 × 256 = 1,998,848). Hardware is an Apple M4 Pro, bfloat16, four micro-batches. The Armenian Stage 2 numbers above were measured on CARC CUDA.

The token cut matches the `keep_marks_target` tokenizer, not the shipped one. FLORES `dev` goes from 185,113 tokens to 38,931, a ratio of 0.210. In `results/vocab/summary.csv`, `keep_marks_target` +4,096 has token ratio 0.210 and 8.73 bytes/token; shipped +4,096 has 0.351 and 5.22 bytes/token. The prefill measurement is 8.47 bytes/token. The note never names the pretokenizer.

| Arm | Telugu held-out | English probe | FLORES Telugu | FLORES English | FLORES Telugu tokens | Telugu bytes seen |
|---|---|---|---|---|---|---|
| Stock | 1.036 | 1.418 | 1.138 | 1.259 | 185,113 | — |
| Stage 1, new rows | 0.824 | 1.418 | 0.957 | 1.259 | 38,931 | 18.45 MB |
| Stage 2 | **0.720** | 1.307 | **0.839** | 1.184 | **38,931** | 16.09 MB |
| Baseline, same whole-model budget | **0.710** | 1.298 | **0.815** | 1.170 | 185,113 | 4.98 MB |

The English probe is a FineWeb sample. FLORES English is the parallel `dev` set. Stock is 1.418 on the probe and 1.259 on FLORES. Stage 1, with old rows frozen, leaves both English numbers flat. Stage 2 and the baseline both improve them.

Held-out Telugu falls from 1.036 to 0.710 on the baseline, a 31% drop. Stage 1 reaches 0.824, which is two-thirds of the stock-to-Stage-2 drop (0.212 of 0.316). Stage 2 then lands at 0.720, 0.010 above the baseline. On FLORES the same gap is 0.024 (0.839 vs 0.815). One seed. The note flags both gaps as small enough to move.

Text exposure is not matched once Stage 1 is counted. Stage 2 and the baseline share the whole-model token budget, and the baseline saw 4.98 MB of Telugu. The extended model saw 18.45 MB in Stage 1 plus 16.09 MB in Stage 2, 34.5 MB, about seven times the baseline. After NFC, the training corpus and FLORES `dev` / `devtest` share no exact line.

Belebele `tel`, 900 questions. No contrast is significant. The closest are Stage 1 vs stock on summed log-prob (p = 0.072) and Stage 2 vs Stage 1 on per-byte (p = 0.057).

| Arm | Summed log-prob | Log-prob per byte | Rules agree |
|---|---|---|---|
| Stock | 0.307 | 0.260 | 56% |
| Baseline | 0.306 | 0.262 | 57% |
| Stage 1 | 0.280 | 0.244 | 47% |
| Stage 2 | 0.293 | 0.264 | 49% |

| Contrast | p, summed | p, per byte |
|---|---|---|
| Stage 2 vs baseline | 0.41 | 0.93 |
| Stage 2 vs stock | 0.38 | 0.82 |
| Stage 1 vs stock | 0.072 | 0.34 |
| Stage 2 vs Stage 1 | 0.23 | 0.057 |
| Baseline vs stock | 1.00 | 0.92 |
| Stage 1 vs baseline | 0.075 | 0.23 |

This is the point of difference with Armenian. On the CARC Armenian file, per-byte scoring put the extended models below stock (Stage 2 −5.6 pt, p = 0.0006). On Telugu the same rule does not separate the arms, and Stage 2 is the highest of the four (0.264). Per-byte accuracy sits at 0.244–0.264, against a chance floor of 0.25. Summed log-prob puts stock 5.7 points above chance, so a small reading-comprehension gap is hard to see either way. The two rules agree on 47–49% of extended-model answers and 56–57% of original-tokenizer answers.

Generation is 100 FLORES `dev` prompts, greedy, token 4-grams. Lower is less repetition. This is the 100-prompt Stage 2 number the Armenian CARC file does not have.

| Arm | Telugu mean | Telugu median | English mean |
|---|---|---|---|
| Stock | 0.258 | 0.175 | 0.327 |
| Stage 1 | 0.590 | 0.675 | 0.327 |
| Stage 2 | 0.536 | 0.798 | 0.042 |
| Baseline | 0.186 | 0.088 | 0.061 |

Stage 2’s Telugu mean is 2.9× the baseline’s. The median gap is wider (0.80 vs 0.09). English generation calms for both whole-model arms and stays at the stock rate when only new rows are trained. The note’s caveat belongs on the slide: an extended token covers about 4.6× as many bytes (8.47 / 1.82), so a repeated 4-gram is a longer stretch of text. A decoded-text repetition rate is not in the note.

Prefill, 100 FLORES `dev` sentences, 35,977 bytes, bfloat16, Apple MPS, median of 20 runs after 5 warm-ups:

| Arm | Tokens | Bytes/token | Median time | Bytes/sec |
|---|---|---|---|---|
| Stock | 19,744 | 1.82 | 7.96 s | 4,521 |
| Stage 2 | 4,249 | 8.47 | 3.54 s | 10,172 |
| Baseline | 19,744 | 1.82 | 7.98 s | 4,511 |

Stage 2 uses 22% of the tokens and 44% of the time: **2.25×** the bytes per second, a 56% cut in wall clock. The same note mentions a separate Mac benchmark on long, batched Armenian inputs at **4.5×**. That figure is not the committed Armenian MPS file, which is 2.06× bytes/sec on 100 short sentences at batch 1 (`results/inference_benchmark.json`), and it is not the CARC or 3080 result, where the same token cut did not move wall clock.

Side by side with Armenian Stage 2, the shape is the same and the Belebele result is not.

| | Telugu (this note) | Armenian (CARC) |
|---|---|---|
| FLORES tokens, stock → extended | 185,113 → 38,931 (0.21×) | 139,222 → 39,009 (0.28×) |
| FLORES target BPB, stock / Stage 2 / baseline | 1.14 / 0.84 / 0.82 | 1.54 / 1.03 / 1.02 |
| FLORES English, stock / Stage 2 / baseline | 1.26 / 1.18 / 1.17 | 1.26 / 1.15 / 1.14 |
| Stage 1 holds English | yes (1.259 and probe 1.418) | yes (1.26) |
| Belebele per byte, extended vs stock | no separation; Stage 2 highest | Stage 2 worse, p = 0.0006 |
| Repetition, extended vs baseline | 0.54 vs 0.19 (100 prompts) | 0.52 vs 0.21 (5 prompts) |
| Prefill wall clock | 0.44× on MPS | 1.00× on CARC CUDA |

---

## What is safe to claim, and what is still open

Safe, and backed by a committed table:

- Two languages share a 5–7× premium for opposite reasons, and continued BPE behaves differently on them. Armenian under the shipped regex reaches 1.46× at +4k. Telugu under that regex stalls at 2.46×. Keeping Telugu vowel signs inside words reaches 1.45× and leaves every other FLORES+ language token-identical.
- The stall is a property of the split regex. Tamil and Llama-Telugu stall the same way. Amharic, with no vowel marks, does not.
- Global “keep combining marks” is a different intervention. It spends Qwen’s existing Thai rows, which the shipped regex cannot emit. 1,578 of Qwen’s Thai tokens are in that category.
- On both languages, training only the new rows recovers a large share of the bits-per-byte gap and holds English. On Telugu that share is about two-thirds of the way from stock to Stage 2 (held-out 1.036 → 0.824 → 0.720).
- Stage 2, with the body unfrozen and English mixed back in, lowers target and English BPB on both languages. A full finetune of the original model on the same mix matches those BPB numbers and spends 3.6× the tokens on Armenian and 4.8× on Telugu. The baseline is slightly ahead on the target: Telugu held-out 0.710 vs 0.720, FLORES 0.815 vs 0.839.
- Adding 4,096 tokens costs about 0.7% of parameters. Net cost of the Telugu tokenizer at `keep_marks_target` +4k is 0.21× stock. The trained Telugu model realizes that ratio on FLORES `dev` (0.210) and, on an M4 Pro, turns it into 2.25× the bytes per second.

Open, and should be said out loud:

- **The extended model is cheaper, and the baseline still wins quality by a small margin on loss and a large margin on repetition.** Belebele does not rise on either language. On Armenian, per-byte scoring finds the extended models worse. On Telugu it finds no difference. Telugu Stage 2 repetition is 0.54 against the baseline’s 0.19, on 100 prompts.
- **The Telugu comparison gives the extended model more text.** Stage 2 and the baseline share a whole-model budget. Counting Stage 1, the extended model saw about 7× as much Telugu (34.5 MB vs 5.0 MB). The 0.01–0.02 BPB gap is one seed.
- **Telugu English retention is weakly identified.** The note says the probe and the replay came from the same FineWeb stream. The Armenian pipeline keeps those files apart.
- **Replay ratio is one point.** 0.25 was the starting value. The config does not fix a ratio, and 0 / 0.1 / 0.25 were not swept.
- **Latency depends on the device and the batch.** Telugu MPS, short sentences: 2.25× bytes/sec. The Telugu note’s 4.5× is a separate long, batched Armenian Mac run. Committed Armenian MPS, short sentences: 2.06×. CARC and the 3080, batch 1: about 1× wall clock.
- **Repetition is counted on tokens.** Extended tokens cover ~4.6× as many Telugu bytes, so the rates are not yet on a common unit of text. Armenian Stage 2 repetition is still 5 prompts. Telugu Stage 2 is 100.
- The Telugu commit is not in this clone, and the note does not name the pretokenizer. CARC wall-clock hours for Armenian Stage 2 are not in the repo. The 3080 hours are.

---

## Slides

`.contexts/slide-initial.md` is a seven-slide summary. Telugu is on slides 1, 3, 5, 6, and 7, as the Mac whole-model run next to Armenian on CARC. The deck’s conclusion matches the tables: fewer pieces, bits per byte tied with the original-tokenizer baseline, comprehension and repetition worse, speedup only where the piece count is the bottleneck.

Checked against `training_summary.csv`, the 3080 Belebele files (paired by question, exact McNemar), the CARC Stage 2 files, and `TeluguRunResults.md`.

| Slide claim | Verdict |
|---|---|
| Armenian 5.25×, Telugu 7.04×; +4,096 ends at 1.46× and 1.45× | Right pair. 1.46 is Armenian under the shipped regex. 1.45 is Telugu under `keep_marks_target`. Telugu under the shipped regex stalls at 2.46×. Slide 2 says “adding 4,096 pieces” and does not name the regex. Slide 7 does say the causes differ. |
| 3080 held-out: new rows 1.133, English 1.260 → 1.261; equal compute 1.125 / 1.165; equal text 1.105–1.113, 7M pieces, 0.51 h vs 0.15 h; all-embeddings 1.028 and English 1.95; new rows at 1e-4 end at 1.431 from 1.89 | Matches `training_summary.csv` after rounding. |
| “from 1.435 to 1.133” | 1.435 is stock’s held-out score on the original tokenizer. The extended model’s own path is **1.887 → 1.133**. The 1.89 later on the same slide is the right starting value. |
| “1.105 to 1.113” | The two matched-text learning rates after training, not a change during a run. |
| “a tie” at equal compute | True on held-out Armenian (1.133 vs 1.125). On FLORES `dev` those same arms are 1.225 vs 1.152. |
| Best new-rows model loses 4.1 Belebele points, p = 0.01 | 243/900 vs stock 280/900, −4.1 pt, exact McNemar p = 0.0098. |
| Two of four new-rows-only runs are significant, and all four sit below stock | The two 3080 rates: p = 0.010 and p = 0.013. CARC Stage 1 is p = 0.29. Telugu Stage 1 is p = 0.072. |
| After whole-model training, Armenian 29.7 vs 31.3 and Telugu 29.3 vs 30.6, no longer significant | Stage 2 vs the original-tokenizer baseline, summed log-prob. p = 0.30 and p = 0.41. 31.3 and 30.6 are the baselines, not stock (stock is 31.0 and 30.7). |
| Per-byte scoring splits by vocabulary in Armenian and not in Telugu | Matches. The deck is right to keep that out of the main result. |
| Telugu 0.710 vs 0.720, one seed, two-thirds already from the new rows | Held-out, not FLORES (FLORES is 0.815 vs 0.839). Two-thirds is (1.036 − 0.824) / (1.036 − 0.720). |
| Telugu repetition about 3×, on 100 prompts; Armenian Stage 2 repetition not reported because it is 5 prompts | 0.536 / 0.186 = 2.9×. The October Armenian file has 100 prompts, and it is Stage 1 only. |
| 70–79% fewer pieces; Mac 2.25× on single sentences and 4.5× on long batched input; a fast GPU with short sentences is barely faster | 70% is the Armenian prefill cut (15,094 → 4,442, **3.40×**). 79% is Telugu FLORES (185,113 → 38,931, **4.75×**). 2.25× is the Telugu M4 Pro measurement. 4.5× is the separate long-batched Armenian Mac run in the Telugu note. CARC is 1.00× wall clock; the 3080 is 0.92×. |
| H2, the original vocabulary needs 3.4× the compute on the same text | 3.4× is the Armenian prefill ratio. The 3080 matched-text arm is 3.5× (7.0M / 2.0M tokens). Telugu is 4.8×. Slides 5 and 7 already use the 70–79% range for both languages. |
| English rose past stock after whole-model training, including FLORES English in Telugu | FLORES English, Telugu: 1.259 → 1.184 (Stage 2) and 1.170 (baseline). Armenian CARC does the same: 1.259 → 1.146 and 1.137. |
| Nine models were trained on the 3080 | Eight runs are in `training_summary.csv`. Stock is the ninth model and was not trained. |
| Armenian ends at 0.965 either way; the CARC new-rows run is 1.138, against the rerun’s 1.133 | 1.133 is the 3080 held-out score. **0.965 and 1.138 are not in the committed CARC files.** Those files report FLORES: Stage 1 1.230, Stage 2 1.033, baseline 1.024. 1.138 is also Telugu’s stock FLORES bits per byte, a different quantity. |

Slide 5’s English caveat says the whole-model runs test and train on English from the same web source. The Telugu note says the probe and the replay came from the same FineWeb stream. The Armenian pipeline keeps those as different files, and the CARC English number above is FLORES, which training holds out. Slide 7 already treats that FLORES movement as the cleaner observation.
