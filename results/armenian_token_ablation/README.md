# Planned Armenian token-count ablation

**Status: prepared, not trained.** Tokenizer/model initialization was completed
locally for +1,024 and +2,048. No new quality or speed result is claimed here.

## Controlled question

Does a smaller vocabulary extension improve the compression/quality tradeoff?
Compare 0, +1,024, +2,048, +4,096 continued-BPE merges, all prefixes of the same
Armenian `shipped` merge list. Do not change the pre-tokenizer or relearn merges.

Use the local v3 recipe, not the CARC AdamW recipe:

- Stage 1: whole embedding, LR 1e-4, FP32 Adafactor, seed 0.
- Stage 2: all parameters, LR 2e-5, FP32 Adafactor, seed 0.
- Exactly the same raw text, segmentation and order as v3: 12,041 Stage 1
  segments (2,097,341 bytes), 9,004 Stage 2 segments (1,398,373 bytes).
- Replay is about 25% English raw bytes, not tokens.
- This is matched-text. It is not equal tokens, equal training time or equal FLOPs.

The existing 0/+4,096 matched-text checkpoints and quality rows are reused after
checking weights, manifests, relevant training source files, Python/Torch/
Transformers versions and policy/LR/seed. New +1,024/+2,048 checkpoints undergo
fresh Stage 1 and Stage 2. All resulting exposure logs must match v3 exactly.

The smaller initializations were also checked tensor-by-tensor against the
+4,096 mean-init model: shared body weights and the inherited embedding prefixes
are exactly equal. Intermediate tokenizers fit every existing manifest segment
within 256 tokens. `initialization_checks.json` and `plan.json` retain the checks.

## Outputs after running

- `new_flores.json`, `new_belebele.json`: new sizes at both training stages,
  plus checkpoint/data/result provenance sidecars.
- `prefill.json`, `decode.json`: all four Stage 2 sizes plus stock measured in
  the same timing jobs. Cross-run timing is not reused.
- `quality.json`: unified original/new quality rows with checkpoint identities
  and explicit source runs.
- `*.cost.json`, `status.json`: job wall times and progress.

Existing v3 quality results and new quality results must share an exact evaluated
data hash. Timing jobs report output lengths/text: bytes/s is not equal-quality
work. The experiment remains a one-seed ablation, not hyperparameter tuning on
Belebele or a claim that every size has been trained at multiple learning rates.

On the prepared Mac, run:

```bash
bash scripts/run_armenian_token_ablation.sh
```

Training text and model weights are local/ignored. A new clone requires the
prepared v3 manifests and reference checkpoints whose identities are in the plan;
this repository does not redistribute FLORES or training corpus text.
