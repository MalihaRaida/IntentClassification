**Macro-F1 under each context setting (test set, n=47). Encoder models: seed 42 only; -- marks settings that were not run (C4 for encoders).**

| Model | C0: Comment only | C1: + reviewed code | C2: + conversation thread | C3: + PR title/description | C4: + all context |
|:--|--:|--:|--:|--:|--:|
| TF-IDF+LR | 0.355 | 0.335 | 0.270 | 0.335 | 0.365 |
| TF-IDF+SVM | 0.341 | 0.349 | 0.341 | 0.347 | 0.347 |
| BERT | 0.322 | 0.278 | 0.226 | 0.176 | -- |
| CodeBERT | 0.257 | 0.146 | 0.216 | 0.091 | -- |
| Llama ZS | 0.645 | 0.606 | 0.660 | 0.618 | 0.577 |
| Llama FS | 0.678 | 0.614 | 0.662 | 0.634 | 0.447 |
| Qwen ZS | 0.710 | 0.672 | 0.658 | 0.680 | 0.584 |
| Qwen FS | 0.807 | 0.598 | 0.616 | 0.633 | 0.572 |
