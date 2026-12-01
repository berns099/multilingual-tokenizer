# **Telugu Run Results**

CSCI 544 Group 9 · Nov 28, 2026 · @LO · commit a7ee94b (branch leo/telugu-adaptation)

Adding 4,096 Telugu tokens to Qwen3-0.6B cut the token count on FLORES dev by 79% and made input processing 2.25× as fast on the Mac. The baseline with the original tokenizer scored slightly better on held-out Telugu, at 0.710 bits per byte versus 0.720 for the extended model after stage 2\.

Continued pretraining with the original tokenizer lowered held-out Telugu loss from 1.036 to 0.710 bits per byte, a 31% reduction. Armenian showed the same general pattern. The extension improved input efficiency, and the baseline had the lowest language modelling loss.

## **Language modelling**

The baseline scored slightly better than stage 2 on both Telugu evaluations. Both models also improved on the two English evaluations compared with stock Qwen. We report bits per byte because it lets us compare models across tokenizers. Lower scores are better.

| Arm | Telugu held-out | English probe | FLORES dev Telugu | FLORES dev English | FLORES Telugu tokens | Telugu bytes seen |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| Stock Qwen3-0.6B | 1.036 | 1.418 | 1.138 | 1.259 | 185,113 | — |
| Stage 1: extended, body frozen | 0.824 | 1.418 | 0.957 | 1.259 | 38,931 | 18.45 MB |
| Stage 2: extended, body unfrozen | 0.720 | 1.307 | 0.839 | 1.184 | 38,931 | 16.09 MB |
| Baseline: stock tokenizer, body unfrozen | 0.710 | 1.298 | 0.815 | 1.170 | 185,113 | 4.98 MB |

Stage 2 and the baseline each trained for 488 optimizer steps with a batch size of 16, a sequence length of 256, a learning rate of 2e-5, seed 0, and 25% English replay. Stage 2 started from the stage 1 checkpoint, so the extended model saw 34.5 MB of Telugu across both stages, about seven times the baseline’s 5 MB.

In stage 1, we trained only the 4,096 new embedding rows. That brought held-out Telugu loss down to 0.824 bits per byte, about two-thirds of the improvement from stock to stage 2\. Armenian showed a similar share.

## **Reading comprehension**

None of the model comparisons on Belebele were statistically significant under either scoring rule. Each of the 900 questions has four choices, so chance accuracy is 25%.

| Arm | Summed log-prob | Log-prob per byte | Agreement between rules | Tokenizer |
| :---- | :---- | :---- | :---- | :---- |
| Stock | 0.3067 | 0.2600 | 56% | stock |
| Baseline | 0.3056 | 0.2622 | 57% | stock |
| Stage 1 | 0.2800 | 0.2444 | 47% | extended |
| Stage 2 | 0.2933 | 0.2644 | 49% | extended |

We used two-sided exact McNemar tests to compare the models’ answers on the same questions.

| Contrast | p, summed log-prob | p, per byte |
| :---- | :---- | :---- |
| Stage 2 vs baseline | 0.4064 | 0.9341 |
| Stage 2 vs stock | 0.3816 | 0.8181 |
| Stage 1 vs stock | 0.0722 | 0.3379 |
| Stage 2 vs stage 1 | 0.2299 | 0.0567 |
| Baseline vs stock | 1.0000 | 0.9219 |
| Stage 1 vs baseline | 0.0750 | 0.2326 |

In Armenian, per-byte scoring separated the models by tokenizer (p \< 0.001). The Telugu scores showed no clear separation by tokenizer, and stage 2 had the highest per-byte accuracy at 26.44%.

The two scoring rules agreed on 47–49% of answers for the extended models and 56–57% for the models using the original tokenizer. The Telugu results leave open how much of the Armenian gap comes from the scoring rule itself.

Under per-byte scoring, accuracy ranged from 24.4% to 26.4%, close to the 25% chance level. That makes small differences in reading comprehension hard to detect.

## **Generation and speed**

On the Mac, stage 2 processed Telugu input 2.25× as fast as stock Qwen and scored about three times as high as the baseline on the token repetition measure.

We measured repetition as the share of repeated token 4-grams in greedy continuations from 100 FLORES dev prompts. Lower scores mean less repetition.

| Arm | Telugu mean | Telugu median | English mean |
| :---- | :---- | :---- | :---- |
| Stock | 0.258 | 0.175 | 0.327 |
| Stage 1 | 0.590 | 0.675 | 0.327 |
| Stage 2 | 0.536 | 0.798 | 0.042 |
| Baseline | 0.186 | 0.088 | 0.061 |

On Telugu, the baseline had a lower repetition score than stock Qwen, and both extended models scored higher. On English, repetition fell after whole-model training with either tokenizer.

We timed input processing on 100 FLORES dev sentences (35,977 bytes) using bfloat16 on Apple MPS. The table reports the median of 20 runs after 5 warm-up runs.

| Arm | Input tokens | Bytes per token | Median time | Bytes per second |
| :---- | :---- | :---- | :---- | :---- |
| Stock | 19,744 | 1.82 | 7.96 s | 4,521 |
| Stage 2 | 4,249 | 8.47 | 3.54 s | 10,172 |
| Baseline | 19,744 | 1.82 | 7.98 s | 4,511 |

Stage 2 used 22% as many tokens as stock Qwen and took 44% as long. Short, individual sentences may underuse the GPU. A separate Mac benchmark on long, batched Armenian inputs measured a 4.5× speedup.

## **What the results support**

* The extension used 79% fewer Telugu tokens on FLORES dev and cut input processing time by 56%. Its Telugu loss was within 0.03 bits per byte of the baseline.  
* Both Telugu and Armenian were faster to process with the extended vocabulary. In both runs, the baseline had slightly lower language modelling loss.  
* The extended models scored higher on repetition in greedy generation. The loss and reading comprehension scores capture different aspects of model performance.  
* Per-byte Belebele scores separated the models by tokenizer in Armenian. The Telugu scores showed no clear separation.  
* After NFC normalization, we found zero exact line matches between the Telugu training corpus and FLORES dev or devtest.

## **Caveats**

* **One seed.** The 0.010 held-out gap and the 0.024 FLORES gap could change with a different seed.  
* **Hardware.** The Telugu run used an Apple M4 Pro GPU (MPS). The Armenian run used CARC. We split each stage 2 and baseline batch into four micro-batches to fit in memory and checked that this preserved the gradient.  
* **Training exposure.** Stage 2 and the baseline had the same whole-model training budget. Counting stage 1, the extended model saw about seven times as much Telugu text.  
* **English replay.** We reused the 10 MB replay file to reach the 25% English share. The English probe and replay came from the same FineWeb stream, which limits what these scores can tell us about English retention.  
* **Repetition metric.** The extended tokens span about 4.6 times as many bytes. Measuring repetition on decoded text would make the scores easier to compare across tokenizers.  
* **Belebele.** Stock Qwen scored 5.7 percentage points above chance under summed scoring, so small differences are hard to detect.