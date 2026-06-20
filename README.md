# Model Finetuning TakeMeter Project: AOT Discourse Quality Classifier

A fine-tuned text classifier that evaluates discourse quality in **Attack on Titan (AOT) ending/character discussion**, sourced from Reddit and MyAnimeList forum threads. It sorts comments into three categories, `analysis`, `hot_take`, and `reaction`, and compares a fine-tuned DistilBERT model against a zero-shot Groq (`llama-3.3-70b-versatile`) baseline on the same held-out test set.

> **Note on labels.** This project's starter materials used `analysis` / `hot_take` / `reaction` as an illustrative example taxonomy (drawn from an r/nba-style use case). I evaluated this taxonomy against my own chosen community (AOT discourse) during label design and found the same three distinctions, structured argument vs. confident assertion vs. emotional reaction, mapped cleanly onto how this fandom actually argues about the ending. I kept these three label names unchanged because they were genuinely the most applicable categories for this dataset, not because they were left as a placeholder. The definitions, decision rule, and edge-case handling below were built from scratch for this community (see `planning.md`).

## Community

I chose **Attack on Titan ending/character discourse**. The "was Eren right?" debate splits the fandom and produces a wide spread of discourse quality in one place: structured arguments citing specific scenes and lines, confident opinions with little support, and purely emotional reactions to how the story ended. That spread is exactly the kind of variation a discourse-quality classifier needs, and it's a distinction the fandom already argues about explicitly. I'm also able to verify labels accurately in this domain since I've watched the show.

## Label Taxonomy

Three labels, mutually exclusive:

- **`analysis`**: A structured argument that cites two or more specific, checkable plot or character details that do real argumentative work. If you removed the opinion, a factual case would still remain.
  - *"This is a great analysis, and I agree with most of your points... The one piece I disagree with is the idea that 'the world fought back and tragically destroyed paradis.' This destruction clearly happens hundreds of years in the future..."* This engages with specific scenes and timeline details to make a checkable counter-argument.
  - A comment walking through what Eren's "you are free" line means in light of his stated motivations earlier in the series, tying the claim to two distinct, citable moments.

- **`hot_take`**: A confident evaluative claim with zero or one supporting specific detail; asserts more than it argues. Includes evidence-free analogies/hypotheticals used persuasively.
  - *"Eren was never the hero, he was always going to do this, people just didn't want to see it."*
  - A comment that picks one specific moment (e.g., a callback scene) and uses it as a springboard for a much larger, mostly unsupported claim. One detail isn't enough to count as structural argument.

- **`reaction`**: A primarily emotional or affective response tied to a specific moment, with little to no argumentative content.
  - *"I'm not okay. I just finished the finale and I've been sitting here in silence for twenty minutes."*
  - *"This ending wrecked me. Mikasa's last scene is going to live in my head forever."*

**Decision rule:** Count the specific, checkable claims doing structural work in the argument. 0 to 1 such claims means `hot_take` (if evaluation-coded) or `reaction` (if emotion-coded). 2 or more means `analysis`.

## Hardest Edge Case

The hardest case is a comment that uses **exactly one** specific, real detail to scaffold a much larger claim. It reads like analysis because it cites something concrete, but the citation does decorative work, not structural work. I resolved this by requiring **2+** specific details for `analysis`; a single well-chosen detail is not enough on its own. Full discussion is in `planning.md`.

## Data Collection, Labeling Process, and Distribution

**Source:** Public Reddit threads and MyAnimeList forum threads discussing the AOT ending, "is Eren right" debates, and emotional reactions to the finale. No private or authenticated content.

**Labeling process:** I used Claude to pre-label the full set of collected comments against the decision rule above, then did a verify-and-correct pass over every single pre-assigned label myself before finalizing the dataset. I did not bulk-accept any labels. During this process I caught and fixed a data-integrity issue: early pre-labeling summaries showed me truncated/paraphrased previews (with "..." ellipses) instead of full verbatim text, which risked silently drifting from the source wording. I required the `text` column to always be the full, untruncated, verbatim copy-paste from the original source, with no paraphrasing and no silent edits.

**Label distribution** (208 total examples):

| Label | Count | % of dataset |
|---|---|---|
| reaction | 89 | 42.8% |
| hot_take | 63 | 30.3% |
| analysis | 56 | 26.9% |

No label exceeds 70% of the dataset (imbalance check passes); all labels clear the 20% floor.

**Three genuinely difficult examples and the decisions made:**

1. A comment citing the tree/centipede callback scene (one real, specific detail) used mainly to support a much broader claim about authorial intent that the single detail didn't really substantiate. **Decision:** `hot_take`, not `analysis`. It uses a real detail as a rhetorical anchor rather than as part of a multi-point structural case, which is exactly the pattern the 2+ detail rule exists to catch.
2. Comments combining a specific cited plot detail with strong emotional language in the same breath (e.g., citing a scene and describing being "wrecked" by it). **Decision:** Apply the decision rule strictly. If 2+ structural details are present and doing real work, it's `analysis` regardless of emotional framing layered on top; emotional language alone doesn't downgrade a genuinely argued post.
3. Short, low-information comments (e.g., a single confident sentence with no detail and no clear emotional marker) that don't obviously read as either evaluation-coded or emotion-coded. **Decision:** Treated as `hot_take` by default when the comment is making any kind of judgment claim, however brief, reserving `reaction` for comments that are unambiguously expressing a feeling rather than asserting a position.

During annotation review, 5 specific mislabels were corrected after a full read-through of the dataset: 1 example was removed as too context-dependent/unclear to label confidently, and 4 examples were relabeled from `hot_take` to `reaction` after re-reading showed they were primarily expressing emotion rather than asserting a judgment.

## Fine-Tuning Approach

**Base model:** `distilbert-base-uncased` (HuggingFace), fine-tuned with a 3-class classification head.
**Platform:** Google Colab, free T4 GPU.
**Split:** 70% train (145 examples), 15% validation (31), 15% test (32), stratified by label.

### Key hyperparameter decision (with reasoning)

The starter notebook's defaults (`num_train_epochs=3`, `warmup_steps=50`) produced a model that completely failed to learn: training loss stayed flat (about 1.07 across all 3 epochs), validation accuracy stuck near the 33% random-guess floor for a 3-class task, and the `hot_take` class collapsed to 0.00 precision/recall/F1. The model only ever predicted `reaction`.

**Diagnosis:** With 145 training examples and `per_device_train_batch_size=16`, one epoch is only about 9 to 10 optimizer steps, so 3 epochs totals just **30 steps**. But `warmup_steps=50` meant the learning-rate scheduler was still linearly ramping up from near zero toward the target 2e-5 when training ended at step 30; the model never trained at anything close to its intended learning rate. This is a case where the starter notebook's default warmup value (tuned for a larger expected step count) was mismatched with the actual dataset size.

**Fix:** I changed `warmup_steps` from 50 to 5, and incrementally increased `num_train_epochs` from 3 to 8, then 15, then settled on **11**, watching validation accuracy at each step:

| epochs | warmup_steps | final/peak val accuracy | hot_take F1 |
|---|---|---|---|
| 3 (default) | 50 (default) | 0.452 (flat loss, no real learning) | 0.00 |
| 8 | 5 | 0.839 | 0.17 |
| 15 | 5 | peaked 0.806 (epoch 9 to 11), declined to 0.742 by epoch 15 (overfitting) | 0.43 |
| **11** | **5** | **0.839 (peak, epoch 8)** | **0.62 (final test set)** |

11 epochs was chosen because the 15-epoch run showed validation accuracy peaking around epoch 8 to 11 and then declining while training loss kept dropping, a clear overfitting signal on this small training set. `load_best_model_at_end=True` already protects against this by checkpointing the best validation accuracy, but training to roughly where that peak occurs, rather than well past it, gives a cleaner, more defensible final run. All other hyperparameters (`learning_rate=2e-5`, `batch_size=16`, `weight_decay=0.01`) were left at the starter notebook's defaults.

## Baseline Comparison

**Baseline model:** Groq, `llama-3.3-70b-versatile`, zero-shot (no fine-tuning).
**Prompt:** The system prompt provided the community context, all three label definitions (matching the ones above), one example post per label, the decision rule, and an explicit instruction to respond with only the label name. The full prompt is in the Colab notebook (Section 5).
**Collection:** Run once over the full 32-example test set, `temperature=0`, all 32 responses parsed cleanly (0 unparseable).

## Evaluation Report

### Overall Accuracy

| Model | Accuracy |
|---|---|
| Zero-shot baseline (Groq, llama-3.3-70b-versatile) | **0.875** |
| Fine-tuned DistilBERT | **0.750** |

The fine-tuned model did **not** beat the zero-shot baseline; it underperformed by 12.5 points. This is discussed in the Reflection section below.

### Per-Class Metrics

**Baseline (Groq, zero-shot):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 1.00 | 0.75 | 0.86 | 8 |
| hot_take | 1.00 | 0.80 | 0.89 | 10 |
| reaction | 0.78 | 1.00 | 0.88 | 14 |

**Fine-tuned DistilBERT (final, 11 epochs):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.54 | 0.88 | 0.67 | 8 |
| hot_take | 0.83 | 0.50 | 0.62 | 10 |
| reaction | 0.92 | 0.86 | 0.89 | 14 |

### Confusion Matrix (Fine-Tuned Model, Test Set, n=32)

Rows are true label, columns are predicted label.

| True \ Predicted | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 7 | 0 | 1 |
| **hot_take** | 5 | 5 | 0 |
| **reaction** | 1 | 1 | 12 |

The dominant error is **`hot_take` to `analysis`**: 5 of 10 true `hot_take` examples were misclassified as `analysis`. This single cell accounts for over 60% of all errors (5 of 8 total wrong predictions).

### Specific Wrong Predictions, Analyzed

1. **"Feels so wild to see a show with such intricate and well crafted plots and foreshadowing end this way. It feels like watching an Olympic figure skater take off on a giant, complex twirling somersault..."**
   True: `hot_take`, Predicted: `analysis` (confidence 0.79)
   *Why:* The comment uses sophisticated, evidence-sounding language ("intricate," "foreshadowing") and an extended analogy, but never cites a specific scene, line, or plot detail. It's evaluation dressed in analytical-sounding vocabulary. The model appears to be keying on register and vocabulary ("sounds like analysis") rather than actually counting checkable details, which is exactly the boundary the 2+ detail rule was designed to enforce but that the model hasn't learned to apply.

2. **"For me, attack on titan gets a score of 6/10 as a whole, Season 1 gets a 9/10, Season 2 gets an 8/10..."**
   True: `hot_take`, Predicted: `analysis` (confidence 0.78)
   *Why:* This comment is structured and detailed-*looking* (numeric scores per season), but the scores themselves are unsupported judgments, not checkable plot/character facts. The model likely associates structure and specificity in general with `analysis`, rather than specifically checkable narrative content. A numeric rating list "feels" similar in shape to a cited-evidence argument even though it contains zero actual plot citations.

3. **"Yes in S3 ep 22 when Eren points at the sea and said 'if we kill all our enemies, will we finally be free' in that scene his face expression was so sad and resigned..."**
   True: `analysis`, Predicted: `reaction` (confidence 0.69)
   *Why:* This is the reverse error: a comment with a real, specific, checkable detail (exact episode, exact line, exact framing) that also carries heavy emotional/descriptive language ("so sad and resigned"). The model appears to weight emotionally descriptive language toward `reaction` even when a specific structural citation is present, suggesting it hasn't fully learned that emotional tone and argumentative content can coexist in the same comment. This is the same tension flagged in difficult example #2 above in the labeling process.

### Sample Classifications

| # | Post (truncated for display) | Predicted | Confidence | Correct? |
|---|---|---|---|---|
| 1 | "Feels so wild to see a show with such intricate and well crafted plots..." | analysis | 0.79 | No (true: hot_take) |
| 2 | "I couldn't wait to rewatch and started again almost immediately..." | hot_take | 0.50 | No (true: reaction) |
| 3 | "Of course he was right.. the world was going to exterminate the Eldians..." | reaction | 0.37 | No (true: hot_take) |
| 4 | "Annie and Armin shouldn't be together. And yes, this is a pretty polarizing take..." | hot_take | not captured | Yes |
| 5 | "I'm not okay. I just finished the finale and I've been sitting here in silence..." | reaction | not captured | Yes |

*Row 4 is a reasonable correct prediction: the comment makes a confident evaluative claim ("shouldn't be together") with no specific cited plot detail and explicitly frames itself as "a take," exactly the zero/one-detail, evaluation-coded pattern `hot_take` is defined around. The model's correct call here reflects that this is a comparatively clean case of the boundary it has learned reasonably well (`reaction` precision/recall, 0.92/0.86, was the model's strongest class overall).*

*(Note: confidence scores for rows 4 and 5 were not captured during this run since they came from the correctly-classified subset rather than the printed wrong-predictions list; rows 1 to 3 confidences are from the actual Section 4 output.)*

## Reflection: What the Model Captured vs. What Was Intended

The label definitions were built around **counting specific, checkable narrative details**. The operational test was "does the comment cite two or more facts that would survive if you removed the opinion." What the fine-tuned model actually appears to have learned, based on the confusion matrix and the specific errors above, is closer to **a register/vocabulary classifier**: it associates `analysis` with structured, detailed-sounding, "thoughtful register" language (numbered lists, extended analogies, formal phrasing) regardless of whether that language is anchored to actual checkable plot content, and it associates `reaction` with emotionally descriptive vocabulary (sad, wrecked, grieving) even when that vocabulary is layered on top of a specific, cited detail.

This is a meaningful and specific gap, not a generic "needs more data" observation: **the model learned a surface-level proxy (tone and register) for a feature that was actually supposed to require counting and verifying structural content** (specific scenes, lines, facts). With only 44 `hot_take` training examples, the smallest class, and the one requiring the model to recognize "confident assertion despite sounding articulate," it's not surprising the model defaulted to the easier, vocabulary-based heuristic instead. The errors cluster almost entirely in one direction (`hot_take` to `analysis`, 5 of 8 total wrong predictions) rather than being spread evenly, which supports this being a specific, learnable-but-unlearned boundary rather than general task difficulty. The model handles `reaction` well (F1 0.89) precisely because emotional vocabulary is a much more reliable surface signal than "counting checkable facts" is.

To close this gap, the most promising fix would be more `hot_take` training examples specifically chosen to contrast structured-*sounding* assertions against genuinely evidence-backed ones (e.g., pairs of comments with similar vocabulary/register but differing in whether they cite real plot details). This would directly target the heuristic the model substituted in place of the intended rule, rather than just adding more data of the same kind it already has.

## Why the Fine-Tuned Model Underperformed the Baseline

This is worth stating plainly rather than treated as a failure to explain away: a 70-billion-parameter model (Groq's `llama-3.3-70b-versatile`) that already has broad world knowledge of argumentation, sarcasm, and very likely this specific fandom's discourse patterns from pretraining, given explicit label definitions in its prompt, outperforming a 66-million-parameter model trying to learn the same distinction from scratch using only 145 short labeled examples, is an expected and unsurprising result, not a sign that fine-tuning was done incorrectly. The fine-tuned model still learned something real (it clearly outperforms random guessing, which is 33% for 3 balanced classes, and two of three classes have F1 of 0.67 or higher), but a roughly 1000x smaller model trained on a few hundred examples is not expected to out-reason a much larger pretrained model on a task that benefits heavily from broad world and language knowledge.

## Spec Reflection

**One way the spec helped:** Requiring 2 to 4 *mutually exclusive* labels with an explicit decision rule, before any data collection, forced me to resolve the tree/centipede-style edge case (single-detail-as-rhetorical-anchor vs. genuine multi-point argument) up front. Without that requirement I likely would have drifted into using a fuzzier "feels well-argued" standard that would have been far harder to apply consistently across 208 examples, and likely harder for the model to learn from too, since label noise from inconsistent application would compound the model's existing struggle with the `hot_take` boundary.

**One way implementation diverged from it and why:** The spec's hint table suggests that "fine-tuned barely beats baseline" signals weak fine-tuning value, implicitly expecting fine-tuning to at least match or modestly exceed a zero-shot baseline. In practice, my fine-tuned model finished meaningfully below the baseline (75% vs. 87.5%) even after fixing a real bug (the warmup/epoch mismatch) and tuning epochs to the validation-accuracy peak. I diverged from the expectation that the bar is "beat baseline" by instead treating the comparison itself as the deliverable: a small model trained on roughly 150 examples losing to a much larger pretrained model with explicit instructions is a legitimate, informative outcome, and I prioritized documenting why over chasing a number. Further chasing the gap (e.g., adding more training data, more aggressive class weighting) was outside the time I judged reasonable for the marginal benefit, given the model had already demonstrably learned a real, diagnosable pattern rather than nothing.

## AI Usage

1. **Annotation pre-labeling (disclosed per assignment requirements):** I directed Claude to pre-label all 208 collected comments against my decision rule (count of specific, checkable details; evaluation-coded vs. emotion-coded for the 0 to 1 detail case). Claude produced label suggestions for the full set, which I then reviewed and corrected individually. I did not bulk-accept. I overrode 5 labels after a full read-through: 1 removed as too ambiguous to confidently label, and 4 relabeled from `hot_take` to `reaction`. I also caught and corrected a process issue mid-workflow: Claude was initially showing me truncated/paraphrased ("...") previews of comments in summary tables rather than full verbatim text, which I flagged as a risk of the dataset silently diverging from the original source wording. I required all subsequent work to preserve the full, untruncated, verbatim `text` field.

2. **Fine-tuning debugging:** When the first fine-tuning run produced a model with 50% test accuracy and a `hot_take` class that collapsed to 0.00 F1, I directed Claude to diagnose the cause from the training logs (flat loss, near-random validation accuracy, uniformly low confidence scores). Claude identified that the starter notebook's default `warmup_steps=50` exceeded the actual total training steps (30, given 145 examples, batch size 16, 3 epochs), meaning the learning rate scheduler never finished ramping up before training ended. I implemented the suggested fix (`warmup_steps=5`) and then iteratively tested epoch counts (8, then 15, then 11) myself, running each in Colab and reporting back the actual results rather than having Claude estimate them, which is how the overfitting pattern (val accuracy peaking at epoch 8 to 11, then declining) was caught and used to settle on the final epoch count.

3. **Failure pattern analysis:** I gave Claude the full list of wrong predictions from the final test-set run and asked it to identify a systematic pattern rather than just listing individual misses. It proposed that the model is using surface-level register/vocabulary cues (structured-sounding phrasing, emotional vocabulary) as a proxy for the intended signal (presence of checkable, specific narrative detail), and pointed to the directional skew in the confusion matrix (`hot_take` to `analysis` accounting for the majority of errors) as supporting evidence. I verified this by re-reading the specific flagged examples myself (e.g., the "Olympic figure skater" comment and the numeric-rating comment) and confirmed both genuinely lack cited plot details despite sounding structured, which matched the proposed pattern rather than requiring me to discard or revise it.

## Repo Contents

- `planning.md`: design decisions made before/during data collection (labels, edge cases, data plan, evaluation metrics, success threshold, AI tool plan)
- `README.md`: this file
- `takemeter_dataset.csv`: 208 labeled examples (`text`, `label`)
- `takemeter_notebook.ipynb`: completed Colab notebook (data prep, fine-tuning, baseline, evaluation)
- `evaluation_results.json`: exported metrics summary
- `confusion_matrix.png`: exported confusion matrix image (supplementary to the markdown table above)
