# Ablations

What was actually varied, then what is still a single point. Tokenizer numbers are FLORES+ `devtest` paired median premiums from `results/vocab/summary.csv` unless noted. Training numbers are bits per byte.

---

## Already run

### 1. New-token budget, under a fixed pre-tokenizer

`configs/vocab.yaml`. Merges are learned once up to 4,096 and the smaller sizes are prefixes, so 1,024 and 2,048 are not separate training runs of the merge learner. Scored at 0, 1,024, 2,048, and 4,096. English encoding stays identical at every point (`eng_token_ratio = 1.0`), because a pure-ASCII merge is refused.

Telugu under the shipped regex falls from 7.04× to 2.58× at +1,024 and then stalls: +4,096 is 2.46×. Armenian under the shipped regex keeps falling: 5.25×, 1.90×, 1.67×, 1.46×. Net cost at +4,096 is 0.35× for Telugu shipped and 0.28× for Armenian.

No model was trained at any size except +4,096.

### 2. Pre-tokenizer, at a fixed budget

Same config, three splitters: `shipped` (Qwen’s regex), `keep_marks_target` (combining marks of the target script stay inside words), `keep_marks` (every combining mark, the comparison condition).

Armenian is identical under all three. Its characters were already in the vocabulary. Telugu is not: `keep_marks_target` +4,096 reaches 1.45× and a net cost of 0.21×, against 2.46× under `shipped`. `keep_marks` matches `keep_marks_target` on Telugu and is a different intervention everywhere else.

`results/vocab/pretokenizer_side_effects.csv` scores both changed splitters with zero new merges, on every FLORES+ language. `keep_marks_target` aimed at Telugu changes Telugu by 4 tokens in 193,169 and no other language. Aimed at Armenian, it changes nothing. Global `keep_marks` changes 33 languages, including Thai from 70,202 tokens to 40,017.

### 3. Does the ceiling depend on this script and this model

`configs/vocab_study_qwen.yaml`, `configs/vocab_study_llama.yaml`. Same continued-BPE pipeline, `shipped` against `keep_marks_target`, budgets 0 through 4,096.

| Model | Language | Why | Shipped +4,096 | keep_marks_target +4,096 |
|---|---|---|---|---|
| Qwen3 | Tamil | Brahmic, like Telugu | 2.68×, from 6.20× | 1.41× |
| Qwen3 | Amharic | uncovered, vowels are not marks | 1.38×, from 4.07× | 1.38×, identical at every budget |
| Llama 3.2 | Telugu | same language, other tokenizer | 2.47×, from 8.28× | 1.47× |

The unreachable-token audit (`results/vocab_study/unreachable_tokens.csv`) is the mechanism check for the Thai side effect. Qwen has 1,661 vocabulary entries its own split regex can never emit. 1,578 of them are Thai, and all 1,578 encode as themselves once combining marks stay inside words.

### 4. What is trained, at what rate, on how much text

`results/armenian_matched/`, eight runs, one RTX 3080, commit `f376b71`, seed 0, batch 16×256, sequential order. Armenian only. Stage 1 only: the body stays frozen. Learning rate was chosen on held-out Armenian, never on FLORES or Belebele.

Three trainable sets, each at 1e-3 and 1e-4:

- new rows only, extended vocabulary (+4,096)
- every embedding row, extended vocabulary
- every embedding row, original vocabulary

Budget on top of that. Matched compute is 2M tokens for every arm: 13.1 MB of Armenian with the extended vocabulary, 3.7 MB with the original. Matched text gives the original vocabulary the same 13.1 MB, which costs it 7.0M tokens, at both learning rates.

Held-out Armenian after training, with English in the same cell:

| Arm | 1e-3 | 1e-4 |
|---|---|---|
| New rows, from 1.887 | **1.133** / 1.261 | 1.431 / 1.261 |
| Whole embedding, extended, from 1.887 | **1.028** / 1.947 | 1.323 / 1.338 |
| Original vocabulary, 2M tokens, from 1.435 | **1.125** / 1.952 | 1.165 / 1.309 |
| Original vocabulary, same 13.1 MB, from 1.435 | 1.105 / 2.319 | 1.113 / 1.411 |

Stock held-out is 1.435 / 1.260. Each 2M-token arm took about 0.15 GPU hours. The 7M-token arms took about 0.51 hours.

The new-row arm at 1e-3 is the one that moves Armenian and holds English. Training old rows, on either vocabulary, moves English. Belebele summed log-prob drops for every new-vocabulary arm. The best new-row model is 243/900 against stock 280/900, exact McNemar p = 0.0098.

### 5. Extended vocabulary against the original, after the body is unfrozen

One comparison, run twice. Stage 1 trains the new rows. Stage 2 unfreezes the whole model from that checkpoint. The baseline unfreezes the original model. Both whole-model arms see 2M tokens, batch 16×256, learning rate 2e-5, seed 0, 25% English replay. `--trainable` was `all` both times. The `body` choice in `stage2.py` was not used.

Armenian on CARC, FLORES `dev` (`results/vocab/hye_Armn/eval_stage2.json`):

| Arm | Armenian | English | Tokens |
|---|---|---|---|
| Stock | 1.538 | 1.259 | 139,222 |
| Stage 1 | 1.230 | 1.259 | 39,009 |
| Stage 2 | 1.033 | 1.146 | 39,009 |
| Baseline | 1.024 | 1.137 | 139,222 |

Telugu on an M4 Pro, from `.contexts/TeluguRunResults.md`. Held-out first, FLORES `dev` in parentheses:

| Arm | Telugu | English probe (FLORES) | FLORES tokens |
|---|---|---|---|
| Stock | 1.036 (1.138) | 1.418 (1.259) | 185,113 |
| Stage 1 | 0.824 (0.957) | 1.418 (1.259) | 38,931 |
| Stage 2 | 0.720 (0.839) | 1.307 (1.184) | 38,931 |
| Baseline | 0.710 (0.815) | 1.298 (1.170) | 185,113 |

On both languages the baseline matches Stage 2 on bits per byte and spends the original token count. Stage 1, with only new rows moving, holds English and takes about two-thirds of the Telugu held-out drop. Belebele does not separate Stage 2 from the baseline on summed log-prob (Armenian p = 0.30, Telugu p = 0.41). Per-byte scoring does separate them in Armenian (Stage 2 worse, p = 0.0006) and does not in Telugu.

---

## Worth running

Each of these is one knob the runs above left fixed. The merges for the tokenizer variants already exist, and Stage 2 already accepts the flags.

### 1. Replay ratio

`carc_armenian.sbatch` sets `--replay-ratio 0.25` and says the number is a starting point. Run 0, 0.1, and 0.25, and change both arms together. Ratio 0 is the informative one: target text only, no English mixed in. It says whether the English bits-per-byte drop and the calmer English generation belong to the replay. The slide line that plain-text training may be undoing chat tuning is this confound.

### 2. Freeze the embeddings in Stage 2

`stage2.py` accepts `--trainable body`: the transformer trains, the embedding rows stay where Stage 1 left them. One run, continued from the existing Stage 1 checkpoint. It attributes the Stage 2 drop in bits per byte to the body learning the new tokens, or to the new rows moving further.

### 3. Match bytes at Stage 2, not tokens

`--bytes` is already the matched-text budget. Stage 2 and the baseline currently share a token budget, so the extended model reads more of the language. On Telugu, counting Stage 1, that is 34.5 MB against the baseline’s 5.0 MB. One baseline given the extended model’s byte count, or one extended run capped at the baseline’s bytes, closes it.

### 4. Train Telugu under the shipped regex

The merges are in `results/vocab/tel_Telu/shipped/`. The tokenizer stalls at 2.46× there and reaches 1.45× once vowel signs stay attached. A new-rows Stage 1 at +4,096 is the check that the ceiling survives training. On the 3080, a 2M-token new-rows arm took about 0.15 GPU hours.

### 5. Train +1,024, not only +4,096

The smaller merge list is a prefix of the list already learned. This is the “how many new pieces are worth it” question, and it tests whether the Belebele drop and the repetition grow with the number of new rows. New-rows Stage 1 is enough for a first answer.

### 6. A second seed, same recipe

Not a new condition. The Stage 2 gap is 0.01 bits per byte on Telugu held-out and 0.02 on Telugu FLORES, one seed. A second seed of the Stage 2 pair is what that gap needs.

Three measurements need the existing checkpoints rather than a new recipe. Armenian Stage 2 repetition was scored on 5 prompts. Telugu repetition is a token 4-gram rate, and an extended token covers about 4.6× as many bytes, so the same rate on decoded text is the fair comparison. Generation latency was never timed. Prefill was, and it already disagrees by device.

FOCUS-style initialization is named on the slides and is not implemented. The only initialization in the repo is the mean of the source pieces.
