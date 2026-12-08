# Hardest test items

Items ranked by mean error rate across model runs (seeded models count as one run, error = share of seeds wrong). `wrong` = runs whose majority prediction is wrong.

## item 117 — gold **CN**, wrong in 8/8 runs (mean error 1.00)

- annotators: unanimous (ANN-MR01=CN(Medium); ANN-SG01=CN(High); ANN-ZN43=CN(High))
- predictions: BERT=EX, CodeBERT=SP, Llama-3.1-8B [few_shot_k2_seed42]=RC, Llama-3.1-8B [zero_shot]=RC, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RQ, Qwen2.5-Coder-7B [zero_shot]=RC, TF-IDF+LR=OB, TF-IDF+SVM=RC

```text
Shouldn't this only apply to bundles with `needsStableName`? In this case, `other.css` is moved into a shared bundle which is fine because it's in HTML and not an entry.
```

## item 312 — gold **OB**, wrong in 8/8 runs (mean error 1.00)

- annotators: majority (ANN-MR01=OB(High); ANN-SG01=OB(High); ANN-ZN43=AK(High))
- predictions: BERT=CN, CodeBERT=CN, Llama-3.1-8B [few_shot_k2_seed42]=CN, Llama-3.1-8B [zero_shot]=CN, Qwen2.5-Coder-7B [few_shot_k2_seed42]=EX, Qwen2.5-Coder-7B [zero_shot]=CN, TF-IDF+LR=SP, TF-IDF+SVM=SP

```text
don't think this is necessary. computation is paid by the tx sender so even if more computation is done and the transaction fails, the sender "pays for the mistake"
```

## item 317 — gold **CN**, wrong in 7/8 runs (mean error 0.85)

- annotators: unanimous (ANN-MR01=CN(High); ANN-SG01=CN(High); ANN-ZN43=CN(Medium))
- predictions: BERT=RQ, CodeBERT=RQ, Llama-3.1-8B [few_shot_k2_seed42]=RQ, Llama-3.1-8B [zero_shot]=RQ, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RQ, Qwen2.5-Coder-7B [zero_shot]=RQ, TF-IDF+LR=CN, TF-IDF+SVM=SP

```text
also, wouldn't this also trigger the warning if they were using the (correct) lowercase naming already? Since `url_page.lower() == sanitized` is true regardless of whether `url_page == "my/page-one.html"` vs. `url_page == "my/Page-One.html"`? Or am I missing something?
```

## item 8 — gold **SP**, wrong in 6/8 runs (mean error 0.80)

- annotators: unanimous (ANN-MR01=SP(High); ANN-SG01=SP(High); ANN-ZN43=SP(High))
- predictions: BERT=SP, CodeBERT=RC, Llama-3.1-8B [few_shot_k2_seed42]=RC, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RC, Qwen2.5-Coder-7B [zero_shot]=RC, TF-IDF+LR=RC, TF-IDF+SVM=RC

```text
Should this be something like
```suggestion
						name: 'permissions_me_type',
```
?
```

## item 18 — gold **EX**, wrong in 6/8 runs (mean error 0.75)

- annotators: unanimous (ANN-MR01=EX(Medium); ANN-SG01=EX(High); ANN-ZN43=EX(Medium))
- predictions: BERT=EX, CodeBERT=EX, Llama-3.1-8B [few_shot_k2_seed42]=EX, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=CN, Qwen2.5-Coder-7B [zero_shot]=SP, TF-IDF+LR=SP, TF-IDF+SVM=SP

```text
`url` is not being ignored by rollup currently but would be very easy to add.
I know it's odd for node code, but I try to keep files "isomorphic" (if that really applies here) by using ES6 imports
```

## item 113 — gold **VF**, wrong in 6/8 runs (mean error 0.75)

- annotators: majority (ANN-MR01=VF(Medium); ANN-SG01=VF(High); ANN-ZN43=RQ(High))
- predictions: BERT=CN, CodeBERT=RQ, Llama-3.1-8B [few_shot_k2_seed42]=CN, Llama-3.1-8B [zero_shot]=CN, Qwen2.5-Coder-7B [few_shot_k2_seed42]=VF, Qwen2.5-Coder-7B [zero_shot]=VF, TF-IDF+LR=SP, TF-IDF+SVM=SP

```text
Won't this waiting step be fulfilled even without the preemption? Maybe it's just worth to verify that at the end both pods are scheduled - preemptor on node1 and victim on node2.
```

## item 143 — gold **RC**, wrong in 6/8 runs (mean error 0.75)

- annotators: majority (ANN-MR01=RC(High); ANN-SG01=SP(High); ANN-ZN43=RC(High))
- predictions: BERT=RC, CodeBERT=SP, Llama-3.1-8B [few_shot_k2_seed42]=SP, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=SP, Qwen2.5-Coder-7B [zero_shot]=SP, TF-IDF+LR=EX, TF-IDF+SVM=RC

```text
Consider initializing and setting the default configuration of the provider when the XML element is not present. This removes the need for setting up the default instance on `ContainerCluster` constructor and the need for removing that component in `setDefaultThreadpoolProvider`
```

## item 278 — gold **EX**, wrong in 6/8 runs (mean error 0.75)

- annotators: majority (ANN-MR01=EX(Medium); ANN-SG01=OB(Medium); ANN-ZN43=EX(High))
- predictions: BERT=OB, CodeBERT=OB, Llama-3.1-8B [few_shot_k2_seed42]=EX, Llama-3.1-8B [zero_shot]=OB, Qwen2.5-Coder-7B [few_shot_k2_seed42]=EX, Qwen2.5-Coder-7B [zero_shot]=OB, TF-IDF+LR=OB, TF-IDF+SVM=RC

```text
FYI This is equivalent to a `::T` return type annotation.
```

## item 89 — gold **SP**, wrong in 5/8 runs (mean error 0.62)

- annotators: unanimous (ANN-MR01=SP(Medium); ANN-SG01=SP(Medium); ANN-ZN43=SP(High))
- predictions: BERT=RQ, CodeBERT=RQ, Llama-3.1-8B [few_shot_k2_seed42]=RC, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=SP, Qwen2.5-Coder-7B [zero_shot]=SP, TF-IDF+LR=RQ, TF-IDF+SVM=RQ

```text
Can't we do this in one summary `DPI Preview`? and list them?
```

## item 263 — gold **OB**, wrong in 5/8 runs (mean error 0.62)

- annotators: majority (ANN-MR01=OB(High); ANN-SG01=RC(High); ANN-ZN43=OB(High))
- predictions: BERT=EX, CodeBERT=EX, Llama-3.1-8B [few_shot_k2_seed42]=EX, Llama-3.1-8B [zero_shot]=OB, Qwen2.5-Coder-7B [few_shot_k2_seed42]=OB, Qwen2.5-Coder-7B [zero_shot]=OB, TF-IDF+LR=EX, TF-IDF+SVM=EX

```text
There's been some changes on main since this PR to add the shasums and symcache:

https://github.com/denoland/deno/blob/3071aa2759a6092fcd56b06eee63303aa3425df0/.github/workflows/ci.generate.ts#L863-L867
```

## item 73 — gold **SP**, wrong in 5/8 runs (mean error 0.60)

- annotators: unanimous (ANN-MR01=SP(High); ANN-SG01=SP(Medium); ANN-ZN43=SP(High))
- predictions: BERT=EX, CodeBERT=CN, Llama-3.1-8B [few_shot_k2_seed42]=CN, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=CN, Qwen2.5-Coder-7B [zero_shot]=CN, TF-IDF+LR=SP, TF-IDF+SVM=SP

```text
Not sure if the bit about how regressors are handled is required.

Similar to above, we don't need to go into detail about implementation that may be confusing to users anyway.
```

## item 136 — gold **SP**, wrong in 5/8 runs (mean error 0.60)

- annotators: unanimous (ANN-MR01=SP(High); ANN-SG01=SP(High); ANN-ZN43=SP(Medium))
- predictions: BERT=RC, CodeBERT=RC, Llama-3.1-8B [few_shot_k2_seed42]=SP, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RC, Qwen2.5-Coder-7B [zero_shot]=SP, TF-IDF+LR=RC, TF-IDF+SVM=RC

```text
`all(urlparse(url).netloc in allowed_netlocs for url in urls)` will be slightly faster and laconic
```

## item 86 — gold **SP**, wrong in 4/8 runs (mean error 0.55)

- annotators: unanimous (ANN-MR01=SP(Medium); ANN-SG01=SP(High); ANN-ZN43=SP(High))
- predictions: BERT=SP, CodeBERT=SP, Llama-3.1-8B [few_shot_k2_seed42]=EX, Llama-3.1-8B [zero_shot]=CN, Qwen2.5-Coder-7B [few_shot_k2_seed42]=CN, Qwen2.5-Coder-7B [zero_shot]=RC, TF-IDF+LR=SP, TF-IDF+SVM=SP

```text
This still won't work for macOS. To get a persistent bookmark, you need to get it from the helper process, which at this point isn't launched yet.

We can make it so it saves the settings only for iOS (which doesn't have this requirement) but it would be inconsistent with macOS. Or we can refactor the code so it will always call `[self.system accessDataWithBookmark]`.
```

## item 235 — gold **RC**, wrong in 4/8 runs (mean error 0.53)

- annotators: majority (ANN-MR01=RC(High); ANN-SG01=SP(High); ANN-ZN43=RC(High))
- predictions: BERT=RC, CodeBERT=RC, Llama-3.1-8B [few_shot_k2_seed42]=SP, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RC, Qwen2.5-Coder-7B [zero_shot]=EX, TF-IDF+LR=SP, TF-IDF+SVM=RC

```text
```suggestion
        /// Gets the color of the window background.
        /// Even though this is not a setting yet, it's retrieved from a "Settings" class to be aligned with other preview handlers that contain this setting.
        /// It's possible it can be converted into a setting in the future.
```
```

## item 40 — gold **RC**, wrong in 4/8 runs (mean error 0.50)

- annotators: unanimous (ANN-MR01=RC(Medium); ANN-SG01=RC(Medium); ANN-ZN43=RC(High))
- predictions: BERT=RQ, CodeBERT=RQ, Llama-3.1-8B [few_shot_k2_seed42]=RC, Llama-3.1-8B [zero_shot]=SP, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RC, Qwen2.5-Coder-7B [zero_shot]=RC, TF-IDF+LR=SP, TF-IDF+SVM=RC

```text
Can we keep the error check in its own hook?  basically leave the exact code that was already there, and just put it after your new hook?
```

## item 333 — gold **AK**, wrong in 4/8 runs (mean error 0.50)

- annotators: unanimous (ANN-MR01=AK(High); ANN-SG01=AK(High); ANN-ZN43=AK(High))
- predictions: BERT=EX, CodeBERT=EX, Llama-3.1-8B [few_shot_k2_seed42]=AK, Llama-3.1-8B [zero_shot]=AK, Qwen2.5-Coder-7B [few_shot_k2_seed42]=AK, Qwen2.5-Coder-7B [zero_shot]=AK, TF-IDF+LR=RC, TF-IDF+SVM=RC

```text
I disagree with this change. A `ThreadManager` shouldn't be implicitly construct from an int.
```

## item 339 — gold **CR**, wrong in 4/8 runs (mean error 0.50)

- annotators: unanimous (ANN-MR01=CR(High); ANN-SG01=CR(Medium); ANN-ZN43=CR(Medium))
- predictions: BERT=RC, CodeBERT=RC, Llama-3.1-8B [few_shot_k2_seed42]=CR, Llama-3.1-8B [zero_shot]=CR, Qwen2.5-Coder-7B [few_shot_k2_seed42]=CR, Qwen2.5-Coder-7B [zero_shot]=CR, TF-IDF+LR=RC, TF-IDF+SVM=RC

```text
Keep for a follow-up PR
```suggestion
```
```

## item 255 — gold **SP**, wrong in 4/8 runs (mean error 0.47)

- annotators: unanimous (ANN-MR01=SP(High); ANN-SG01=SP(Medium); ANN-ZN43=SP(High))
- predictions: BERT=EX, CodeBERT=EX, Llama-3.1-8B [few_shot_k2_seed42]=RC, Llama-3.1-8B [zero_shot]=RC, Qwen2.5-Coder-7B [few_shot_k2_seed42]=SP, Qwen2.5-Coder-7B [zero_shot]=SP, TF-IDF+LR=SP, TF-IDF+SVM=SP

```text
I would throw an error is another model is used with tools, otherwise one would not know that the tool is not used.
```

## item 104 — gold **RC**, wrong in 4/8 runs (mean error 0.45)

- annotators: unanimous (ANN-MR01=RC(Medium); ANN-SG01=RC(High); ANN-ZN43=RC(High))
- predictions: BERT=RC, CodeBERT=EX, Llama-3.1-8B [few_shot_k2_seed42]=EX, Llama-3.1-8B [zero_shot]=RC, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RC, Qwen2.5-Coder-7B [zero_shot]=EX, TF-IDF+LR=RC, TF-IDF+SVM=RC

```text
mention the reason why we used `GetNoTouch` function in the code as a comment.
```

## item 141 — gold **RQ**, wrong in 4/8 runs (mean error 0.45)

- annotators: unanimous (ANN-MR01=RQ(Medium); ANN-SG01=RQ(Medium); ANN-ZN43=RQ(High))
- predictions: BERT=CN, CodeBERT=SP, Llama-3.1-8B [few_shot_k2_seed42]=RQ, Llama-3.1-8B [zero_shot]=RQ, Qwen2.5-Coder-7B [few_shot_k2_seed42]=RQ, Qwen2.5-Coder-7B [zero_shot]=RQ, TF-IDF+LR=SP, TF-IDF+SVM=RC

```text
Are you doing "Icon - Button - Path" instead of "Icon - Path - Button" for a reason? I like the latter because it's more consistent with existing UI (path - button).
```
