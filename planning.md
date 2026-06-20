# Model Finetuning TakeMeter Project: Planning

## 1. Community

I chose **Attack on Titan (AOT) ending/character discourse**, sourced from a mix of Reddit threads and MyAnimeList forum threads.

AOT's ending is one of the most argued-about conclusions in recent anime/manga history. The central question of "was Eren right?" splits the fandom, and that split produces a genuinely wide range of discourse quality in one place. Some commenters build a structured case using specific scenes, lines, and worldbuilding details (e.g., what the Rumbling actually accomplishes, what specific characters say in specific chapters). Others post a strong opinion with little or no textual support. Others are just reacting emotionally to how the story ended, with no real argument at all. That spread, from cited, structural argument to bare assertion to pure affect, is exactly the kind of variation a discourse-quality classifier needs to be interesting, and it's a distinction regulars in this fandom already recognize and argue about explicitly ("that's not analysis, that's just a take"). I'm also comfortable verifying labels in this domain because I've watched the show, so I can judge whether a "specific detail" cited in a comment is actually accurate and load-bearing rather than decorative.

## 2. Labels

Three labels, mutually exclusive:

- **`analysis`**: A structured argument that cites two or more specific, checkable plot or character details (specific scenes, lines, or worldbuilding facts) that do real argumentative work. If you removed the opinion, a factual case would still remain.
  - Example 1: *"This is a great analysis, and I agree with most of your points. I also appreciate how you interpreted the boy with the dog scene, as this is how I see it too. The one piece I disagree with is the idea that 'the world fought back and tragically destroyed paradis.' This destruction clearly happens hundreds of years in the future..."* This engages with specific scenes and timeline details to make a checkable counter-argument.
  - Example 2: A comment walking through what Eren's "you are free" line means in light of his stated motivations earlier in the series, tying the claim to two distinct, citable moments in the story.

- **`hot_take`**: A confident evaluative claim with zero or one supporting specific detail; the post asserts more than it argues. This includes evidence-free analogies or hypotheticals used persuasively (e.g., comparing Paradis's situation to a real-world "nuclear option"). These are rhetorically persuasive but don't cite the actual text, so they count as `hot_take`, not `analysis`.
  - Example 1: "Eren was never the hero, he was always going to do this, people just didn't want to see it." (confident claim, no specific cited evidence)
  - Example 2: A comment that picks one specific moment (e.g., the tree/centipede callback) and uses it as a springboard for a much larger, mostly unsupported claim. One detail is not enough to count as a structural argument.

- **`reaction`**: A primarily emotional or affective response tied to a specific moment, with little to no argumentative content (crying, grief, excitement, "I'm still processing").
  - Example 1: "I'm not okay. I just finished the finale and I've been sitting here in silence for twenty minutes."
  - Example 2: "This ending wrecked me. Mikasa's last scene is going to live in my head forever."

**Decision rule:** Count the specific, checkable claims in the post that do real structural work in the argument (not decorative or cherry-picked detail). 0 to 1 such claims means `hot_take` if the post is evaluation-coded (asserting a judgment), or `reaction` if it's emotion-coded (expressing a feeling). 2 or more such claims means `analysis`.

## 3. Hardest anticipated edge case

The hardest case is a comment that uses **exactly one** specific, real detail to scaffold a much larger claim. It reads like analysis because it cites something concrete and true, but the citation is doing decorative work, not structural work. The argument doesn't actually depend on it, and the rest of the claim is unfalsifiable assertion ("you can't prove it's not true").

Concrete example: a comment that references the tree/centipede callback scene (a real, specific, checkable detail) but uses it mainly to support a sweeping claim about authorial intent that the single detail doesn't really substantiate on its own.

**Handling rule:** I require **2 or more** specific details doing structural work for a post to qualify as `analysis`. A single well-chosen detail is not enough on its own. It has to be part of a multi-point case, not a single rhetorical anchor for an otherwise unsupported claim. Posts that fail this bar but still read as confident evaluation go to `hot_take`, not `analysis`, even when they "sound smart."

## 4. Data collection plan

I'm collecting examples from public Reddit threads and MyAnimeList forum threads discussing the Attack on Titan ending, character motivations (especially "is Eren right" debates), and emotional reactions to the finale. Both sources are public discussion content, no private channels or authenticated content involved.

Target distribution: roughly even across the three labels, with a floor of at least 20% per label and a hard ceiling of 70% for any single label, per the project's imbalance requirement. Given that emotional reaction content tends to be more common in finale-adjacent threads than structured argument, I expect `reaction` to be the most common label and `analysis` the least common. I'll deliberately seek out longer, argument-heavy threads (debate-style posts, "change my mind" threads, meta-discussion posts) to bring up the `analysis` count if it lags behind after an initial collection pass. If any label is still underrepresented after reaching 200 examples, I'll target additional threads that are more likely to contain that label type specifically (e.g., emotional "finale reaction" threads for `reaction`, structured debate threads for `analysis`) rather than padding the dataset with more of whatever's easiest to find.

## 5. Evaluation metrics

Accuracy alone isn't enough here because the classes won't be perfectly balanced, and overall accuracy can hide a model that's just defaulting to the majority class (`reaction`, in my expected distribution) while failing on the minority classes. So I'll report:

- **Overall accuracy**, for a quick comparison against the zero-shot baseline and the 33% random-guess floor for a 3-class task.
- **Per-class precision, recall, and F1**, to see whether the model is systematically over- or under-predicting any one label, and whether any class is being learned at all (a class with F1 near 0 despite reasonable training data signals a labeling or boundary problem, not just "needs more data").
- **A confusion matrix**, because the *direction* of errors matters here. A model confusing `analysis` for `hot_take` is a different and more diagnosable failure than confusing `reaction` for `hot_take`. The first suggests the model isn't learning to count or weigh evidence; the second suggests it's struggling with emotionally-framed evaluative language. The matrix is the only way to see which specific boundary the model hasn't learned.

These are the right metrics for this task specifically because the whole point of this project is to distinguish *types* of discourse, not just to be right on average. A tool that's 80% accurate but never correctly identifies `analysis` posts would be useless for the actual use case (surfacing high-quality argument in a community), even though 80% sounds good.

## 6. Definition of success

I'm defining "good enough" as: **the fine-tuned model must outperform the Groq zero-shot baseline by a meaningful margin (at least +15 points of overall accuracy), and every one of the three classes must reach an F1 score of at least 0.65.**

Reasoning: the project's own evaluation guidance notes that a fine-tuned model "barely beating baseline" means fine-tuning added little, so the threshold needs to reflect a real, not marginal, improvement over zero-shot prompting. The F1 floor of 0.65 (rather than the project's "all F1 ≥ 0.70 = learning well" benchmark) is a deliberately realistic bar given the dataset size (around 200 examples spread across 3 classes means each class has well under 100 training examples after the train/val/test split). I'd rather commit to a threshold I can honestly evaluate against than one calibrated for a much larger dataset. If the model clears both bars, I'd consider it genuinely useful as a first-pass discourse-quality filter for a community moderation or curation tool, not just a classroom exercise. If it doesn't, the evaluation report's job is to diagnose specifically which class or boundary failed and why, rather than treating a miss as a dead end.

## 7. AI Tool Plan

- **Label stress-testing:** Before finalizing the taxonomy, I gave an AI tool my label definitions and the tree/centipede edge case and asked it to generate several borderline AOT-discourse posts that could plausibly sit between `analysis` and `hot_take`, and between `hot_take` and `reaction`. Where the generated posts were genuinely hard to classify cleanly even with the definitions in hand, that was the signal that motivated tightening the `analysis` boundary to require **2+** specific details rather than just one. A single detail was letting borderline `hot_take` posts read as `analysis`.

- **Annotation assistance:** I used an LLM (Claude) to pre-label the full set of collected comments using the decision rule above, then did a verify-and-correct pass over every single pre-assigned label myself before finalizing the dataset. I did not skim or bulk-accept the pre-labels. I'm flagging one specific process issue I caught and fixed during this workflow: early in pre-labeling, the AI tool was showing me truncated/paraphrased previews (using "..." ellipses) in summary tables rather than the full verbatim text, which I flagged as a data integrity risk, since a paraphrased preview could silently drift from the original source text and contaminate the dataset with non-verbatim copies. I required that the actual `text` field in the CSV always be the full, untruncated, verbatim copy-paste from the original Reddit/MyAnimeList source, with no silent edits or summarization. I'll disclose this pre-labeling workflow in the README's AI usage section along with specific examples of labels I corrected.

- **Failure analysis:** Once I have fine-tuned model predictions on the test set, I plan to paste the list of wrong predictions into an AI tool and ask it to identify common themes (e.g., a specific label pair that's consistently confused, short/low-information posts, sarcasm, posts where topic and structure send conflicting signals). I'll treat whatever patterns it surfaces as hypotheses, not conclusions. I'll re-read the actual flagged examples myself to confirm or reject each suggested pattern before including it in the evaluation report, and I'll note in the AI usage section what the tool got right and what I had to discard or correct.
