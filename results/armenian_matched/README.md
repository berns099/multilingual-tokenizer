# Matched Armenian rerun (RTX 3080)

The controlled comparison asked for in the midterm feedback: every arm at learning
rates 1e-3 and 1e-4, matched compute and matched text, all trained and evaluated on
one RTX 3080 from commit `f376b71` (seed 0, batch 16 x 256, `--order sequential`,
micro-batch 4). Checkpoints are not in the repo; every result records the sha256 of
the model file it scored, so a number can be tied to one set of weights.

| Run | Vocabulary | Rows trained | LR | Text read |
|---|---|---|---|---|
| `hye_stage1_new_lr1e-3`, `_lr1e-4` | extended (+4,096) | new rows only | 1e-3, 1e-4 | 13.1 MB (2M tokens) |
| `hye_stage1_emb_lr1e-3`, `_lr1e-4` | extended (+4,096) | whole embedding | 1e-3, 1e-4 | 13.1 MB (2M tokens) |
| `hye_base_emb_lr1e-3`, `_lr1e-4` | original | whole embedding | 1e-3, 1e-4 | 3.7 MB (2M tokens) |
| `hye_base_emb_lr1e-3_text`, `_lr1e-4_text` | original | whole embedding | 1e-3, 1e-4 | 13.1 MB (7.0M tokens) |

## Files

- `training_summary.csv`: one row per run. Held-out Armenian (`hye_bpb_*`, first 100
  documents of `data/train/hye_Armn/heldout.txt`) and English (`eng_bpb_*`, all 997
  FLORES+ English dev sentences, never trained on) bits per byte before and after,
  tokens and bytes read, GPU hours.
- `reports/<run>.json`: the full training report: arguments, git commit, sha256 of the
  training, held-out and English files, GPU.
- `flores/<model>.json`: FLORES+ dev bits per byte (Armenian and English), token counts,
  and 5 greedy generations per language for repetition (too few prompts to report).
- `belebele/<model>.json`: Belebele `hye_Armn`, 900 questions, both scoring rules.
- `inference_benchmark.json`: prefill time over 100 FLORES+ sentences, batch 1,
  bfloat16, all models measured together.
- `logs/`: training console logs.
- `verify_merged_code.json`: after merging main (`a972cca`), the stock model, the
  extended model before training and `hye_stage1_new_lr1e-3` were re-scored with the
  merged code on the same GPU; all 21 checks matched the numbers here exactly.

Note on English: since the merge, `--eval-docs` also caps the English probe (default
100). These runs scored all 997 sentences; pass `--english-docs 1000` to reproduce
them (`scripts/run_matched_armenian.py` does). On the first 100 sentences only, stock
English is 1.4056 instead of 1.2603.
