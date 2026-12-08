**Change in macro-F1 relative to comment-only input (C0). Positive = context helps.**

| Model | C1: + reviewed code | C2: + conversation thread | C3: + PR title/description | C4: + all context |
|:--|--:|--:|--:|--:|
| TF-IDF+LR | -0.020 | -0.085 | -0.020 | +0.010 |
| TF-IDF+SVM | +0.008 | +0.000 | +0.006 | +0.006 |
| BERT | -0.044 | -0.096 | -0.146 | -- |
| CodeBERT | -0.111 | -0.042 | -0.166 | -- |
| Llama ZS | -0.039 | +0.016 | -0.027 | -0.068 |
| Llama FS | -0.064 | -0.016 | -0.043 | -0.231 |
| Qwen ZS | -0.038 | -0.052 | -0.030 | -0.126 |
| Qwen FS | -0.209 | -0.192 | -0.174 | -0.235 |
