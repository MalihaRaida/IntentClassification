# Error analysis

Which intent categories get confused, which comments are hard, and which linguistic factors
go with misclassification, across all 8 model runs on the **test set (47 comments)**.

```
python error_analysis/error_analysis.py
```

Seeded models (BERT, CodeBERT) are pooled over their 5 seeds: confusion counts are means per
seed, and an item counts as "wrong" for that model if at least half the seeds get it wrong.
Outputs are listed in the script's docstring; the main ones are `outputs/confusion_heatmaps.png`,
`outputs/top_confusions.csv`, `outputs/misclassified_comments.csv` (every wrong prediction, with text
and features) and `outputs/hardest_items.md` (the 20 hardest comments, for reading).

> Caveat: 47 test items, and 6 of 10 classes have ≤ 3 examples (AK, AT, CR have 1). Per-class
> and per-feature numbers below are indicative only; treat a difference of one item as noise.

## 1. Most frequent confusions per model

| Model run | Top confusions (gold → pred, mean count) |
|---|---|
| TF-IDF + LR | RC→SP 4, SP→RC 4, AK→RC 1 |
| TF-IDF + SVM | SP→RC 6, CN→SP 2, AK→RC 1 |
| BERT | SP→RC 3.4, SP→EX 1.8, RC→RQ 1.6 |
| CodeBERT | SP→RC 3.4, RC→SP 2.8, CN→RQ 2.0 |
| Llama-3.1-8B zero-shot | **RC→SP 9**, CN→RQ 2, CN→RC 1 |
| Llama-3.1-8B few-shot | SP→RC 3, CN→RQ 2, RC→SP 2 |
| Qwen2.5-Coder-7B zero-shot | **RC→SP 7**, RC→EX 2, SP→RC 2 |
| Qwen2.5-Coder-7B few-shot | CN→RQ 2, SP→CN 2, SP→RC 2 |

Summed over all runs the dominant confusions are:

1. **RC ↔ SP** (27.4 + 24.8): by far the biggest. Directive strength is a matter of degree.
   - The trained/fine-tuned models lean towards **RC** (the majority class, 19/47 test items, ~40% of
     training data): SVM predicts RC for 60% of SP, and for every AK, CR and AT item.
   - The **zero-shot LLMs lean the other way, towards SP**: Llama labels 47% of RC as SP, Qwen 37%.
     They read polite or hedged requests ("Can we…", "Consider…") as optional. Two few-shot
     examples largely fix this (Qwen RC recall 0.47 → 0.89).
2. **CN → RQ** (10.4, 6 of 8 runs): concerns phrased as questions ("wouldn't this also trigger…?
   Or am I missing something?") are read as information requests. No model gets above 0.5 CN recall.
3. **SP → CN** and **OB → CN / EX**, **EX ↔ OB**: the non-directive classes (statements about code)
   blur together. Whether a statement is a *problem* (CN), a *neutral finding* (OB) or *rationale*
   (EX) depends on stance and on who is speaking, which the comment text alone often doesn't show.
4. **Minority classes → RC** for classical/fine-tuned models (AK→RC, CR→RC, AT→EX): they barely
   predict those classes at all. The LLMs get the single AK, CR and AT items right in every run.

Mean error rate by gold class (over runs): EX 0.75, CN 0.66, OB 0.61, SP 0.53, CR/AK 0.50,
AT 0.42, VF 0.38, RC 0.27, RQ 0.16.

## 2. Difficult comment types (from `hardest_items.md`)

23 of 47 items are wrong in at least half of the runs. Recurring patterns:

- **Rhetorical / negative questions whose function isn't asking**: "Shouldn't this only apply
  to…?" (gold CN, wrong in 8/8: RC, RQ, EX, SP, OB all predicted), "wouldn't this also trigger
  the warning…?" (CN → RQ in 7/8), "Can't we do this in one summary?" (SP → RQ/RC). The
  annotation scheme's rule that "Shouldn't this…?" is RC conflicts with cases where annotators
  chose CN, so models that learned the rule get these wrong too.
- **Suggestion blocks with a question wrapper**: "Should this be something like ```suggestion …```?"
  (gold SP; 6/8 predict RC). A GitHub suggestion block looks like a concrete edit request, but the
  framing makes it tentative.
- **Implicit suggestions with no marker**: "`all(...)` will be slightly faster and laconic"
  (SP → RC), "I would throw an error if…" (SP → RC/EX). The intent comes from pragmatics,
  not keywords.
- **Imperative wording used for a soft proposal, and soft wording for a firm request**:
  "Consider initializing…" is gold RC (majority 2-1) but every LLM says SP, because "consider"
  is listed as an SP marker in the prompt. "Can we keep the error check in its own hook?" is
  gold RC but polite.
- **Disagreement/negative stance**: "don't think this is necessary. computation is paid by…"
  is gold OB (2-1 vote, third annotator AK) and wrong in 8/8 (CN or SP). "I disagree with this
  change…" (AK) is read as EX/RC by the trained models.
- **Multi-intent comments**: e.g. item 113 raises a concern *and* asks for verification
  (gold VF, majority vote), item 86 raises a concern *and* proposes two alternatives (gold SP).
  Single-label annotation forces a choice the models don't reproduce.
- **FYI / link-only context**: "FYI This is equivalent to a `::T` annotation" (EX vs OB),
  "There's been some changes on main… <link>" (OB vs EX). Annotators also split on these.

## 3. Linguistic factors (`linguistic_factors.csv`)

Pooled error rate (each model run weighted equally) for items with vs. without a feature;
overall error ≈ 0.41.

| Factor | items | error with | error without | Δ |
|---|---|---|---|---|
| Annotator disagreement (majority vote, not unanimous) | 13 | 0.49 | 0.38 | **+0.11** |
| Inline code (`` `x` ``) | 16 | 0.47 | 0.37 | +0.10 |
| Hedging (might, maybe, not sure, I think…) | 7 | 0.48 | 0.39 | +0.09 |
| First person (I, we, my) | 17 | 0.46 | 0.38 | +0.08 |
| Long (> 40 words) | 6 | 0.48 | 0.40 | +0.08 |
| Mixed signals (question + directive/suggestion marker) | 4 | 0.48 | 0.40 | +0.08 |
| Directive modal (should, must, need to) | 11 | 0.46 | 0.39 | +0.07 |
| Question mark | 15 | 0.40 | 0.41 | ≈0 |
| Code block | 14 | 0.34 | 0.43 | −0.09 |
| Short (≤ 8 words) | 10 | 0.29 | 0.44 | −0.15 |
| Explicit suggestion marker (could, consider, nit, what about…) | 6 | 0.27 | 0.43 | −0.16 |
| @-mention | 2 | 0.10 | 0.42 | −0.32 |

What this shows:

- **Ambiguity in the data predicts model error.** Items the annotators didn't agree on are about
  30% more error-prone. Some "errors" are reasonable alternative labels (item 312: the model's CN
  is arguably as defensible as gold OB).
- **Hedging and first-person stance** go with errors. They make the force of a comment
  ambiguous (RC vs SP vs CN), which is the main confusion axis.
- **Directive modals don't help** (+0.07): "should" appears in RC, SP ("Should this be like…?")
  and CN ("Shouldn't this…?") alike, so it's a misleading cue.
- **A question mark by itself isn't the problem**; what hurts is a question that does something
  other than ask (rhetorical CN, polite RC, SP).
- **Explicit lexical markers help**: comments with "could / consider / nit", @-mentions (CR), or
  short formulaic text are classified much better. Models depend heavily on surface markers and
  fail when intent is implicit.
- **Inline code / long technical comments** are harder: the intent signal is a small part of
  a lot of domain-specific text, which hurts TF-IDF and BERT in particular.

## 4. Per-model observations

- **TF-IDF + LR/SVM**: a majority-class/lexical model. They never predict AK, CR or AT, and
  push every minority class to RC or SP. Highest accuracy among non-LLMs but low macro-F1.
- **BERT / CodeBERT**: high variance across seeds; spread errors across EX/OB/CN; CodeBERT is
  only slightly better on code-heavy comments. Their confusions look like those of the classical
  models, so 766 training items are probably too few for fine-tuning to learn the minority classes.
- **LLMs zero-shot**: get the rare classes right (AK, CR, AT, VF) but **over-predict SP**,
  treating politeness as optionality. Prompt-marker cues ("consider" → SP) override pragmatics.
- **LLMs few-shot**: fix most RC→SP errors. The remaining errors are mostly CN→RQ and SP↔RC/CN:
  hard boundary cases where annotators also disagree.
