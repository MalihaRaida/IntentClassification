**Test-set performance with comment-only input (n=47). Encoder models: mean ± std over 5 seeds.**

| Model | Acc. | Macro-P | Macro-R | Macro-F1 | Weighted-F1 | Kappa | Seeds |
|:--|--:|--:|--:|--:|--:|--:|--:|
| TF-IDF + Logistic Regression | 0.553 | 0.414 | 0.332 | 0.355 | 0.549 | 0.401 | 1 |
| TF-IDF + Linear SVM | 0.596 | 0.474 | 0.313 | 0.341 | 0.536 | 0.410 | 1 |
| BERT-base | 0.472 | 0.290 | 0.283 | 0.265 ± 0.052 | 0.465 | 0.322 | 5 |
| CodeBERT-base | 0.489 | 0.344 | 0.339 | 0.318 ± 0.058 | 0.475 | 0.342 | 5 |
| Llama-3.1-8B-Instruct (zero-shot) | 0.596 | 0.677 | 0.649 | 0.645 | 0.591 | 0.487 | 1 |
| Llama-3.1-8B-Instruct (few-shot, k=2) | 0.638 | 0.706 | 0.717 | 0.678 | 0.627 | 0.538 | 1 |
| Qwen2.5-Coder-7B-Instruct (zero-shot) | 0.617 | 0.702 | 0.734 | 0.710 | 0.615 | 0.523 | 1 |
| Qwen2.5-Coder-7B-Instruct (few-shot, k=2) | 0.787 | 0.822 | 0.816 | 0.807 | 0.790 | 0.726 | 1 |
