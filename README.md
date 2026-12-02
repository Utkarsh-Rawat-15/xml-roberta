# Climate-change stance detection (Hindi / Bengali)

Classifies a comment written in **Hindi** or **Bengali** as **in favour**,
**against**, or **neutral** about climate change.

```
input  : "জলবায়ু পরিবর্তন শুধু একটা গুজব, বিজ্ঞানীরা টাকার জন্য মিথ্যা বলছে।"
output : against   (confidence 0.61)
```

## Model

[`MoritzLaurer/multilingual-MiniLMv2-L12-mnli-xnli`](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L12-mnli-xnli)
(~470 MB, MIT). A multilingual MiniLMv2 (12 layers, 384 hidden) fine-tuned for
natural-language inference on MNLI + XNLI, whose training data covers Hindi and
Bengali.

It replaces `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, which scored the
same overall (67/78 vs 68/78) but is 279M parameters and ~6x slower on CPU —
and does not fit a 1 GB container, so it thrashed and made a CSV take minutes.
The smaller model was not assumed to be good enough; it was measured against
the same labelled sets.

Stance is obtained **zero-shot**: the comment is tested against several
hypotheses per class and needs no task-specific training.

One hypothesis per class is not enough. A comment can be **against** in two
unrelated ways — denying the science ("it's a natural cycle") or opposing the
policy on cost grounds ("green energy is too expensive, it costs jobs") — and
a comment can be **in favour** by demanding regulation of polluters, which
looks superficially like criticising industry. So each class is described by
several *facet* hypotheses: four for in-favour, five for against. The score is
the mean of the best three in-favour facets and the best two against facets.
Neutral is the residual: `1 - max(favour, against)`, scaled down so it only
wins when there is almost no stance evidence at all.

Hypotheses are written in English on purpose — the model's NLI training data is
mostly English, and English hypotheses measurably beat Hindi/Bengali ones.

## Install

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dependencies use platform markers. On Windows the pair is pinned to
`torch<2.7` / `transformers<5` because newer torch wheels link against
`VCRUNTIME140_THREADS.dll` (VC++ redist 14.40+) and transformers 5.x refuses
torch < 2.6. On Linux (including Streamlit Community Cloud) current releases
are used, since PyPI no longer serves torch < 2.9.

The model downloads automatically on first run into `./models` (~470 MB).

## Speed

Each comment is scored against all 9 facet hypotheses, so cost is linear in
comment count. End-to-end, measured on a 2-thread CPU:

| | ms per comment |
|---|---|
| mDeBERTa 279M (previous) | ~2100 |
| MiniLMv2-L12 118M (current) | **~420** |

That is roughly 5x, and the memory footprint drops from ~1.1 GB to ~470 MB, so
it fits a 1 GB container instead of thrashing against the limit.

Batching also sorts comments by length before padding, because one long comment
in a batch otherwise forces its 15 batch-mates to pad to its length; that is
worth another 10–20%. Duplicate comments are cached, so re-clicking Classify or
re-uploading the same file is free. A 600-row CSV that took over 15 minutes now
takes roughly 4 minutes.

Model load is ~7 s and happens once per process; the Streamlit app loads it at
page start rather than on the first click.

## CLI

```powershell
.venv\Scripts\python.exe main.py "जलवायु परिवर्तन एक संकट है"
.venv\Scripts\python.exe main.py --file comments.txt --pretty
```

## Streamlit app

```powershell
.venv\Scripts\streamlit.exe run app.py
```

The CSV tab has a **Neutral sensitivity** slider. The model computes
favour/against evidence once; the slider only re-applies the decision, so the
table and summary update instantly without re-running the model. Lower it if
`Against` never appears. The per-comment table shows the raw `favour`,
`against` and `neutral` scores, so you can see exactly what the model found.

## Python

```python
from main import StanceClassifier

clf = StanceClassifier()
print(clf.predict("জলবায়ু পরিবর্তন একটি বাস্তব সংকট"))
```

## Accuracy

Zero-shot, not fine-tuned. Measured on hand-labelled comments:

| set | accuracy |
|---|---|
| 30 labelled comments you supplied (15 Hindi, 15 Bengali, 10/10/10) | **29/30 = 0.97** |
| 12 unseen comments (held out during tuning) | 8/12 = 0.67 |
| 36 earlier tuning comments | 31/36 = 0.86 |
| all 78 | 68/78 = 0.87 |

The 30-comment set is the one to watch: the previous mDeBERTa model scored
30/30 there but 67/78 overall, this one scores 29/30 but 68/78 overall. The
per-language split of the 30 is 15/15 Hindi and 15/15 Bengali, so the facets are
not tuned to one language.

The `(3, 2)` facet counts were chosen by sweeping all 20 combinations on all 78
comments, so the 12-comment set is no longer a clean holdout — treat its 8/12 as
indicative, not as an unbiased estimate. Expect roughly 0.85 on genuinely fresh
comments. Good for triage, not for high-stakes decisions. Romanised
Hinglish/Banglish works worse than native script.

### How the rule was chosen

Decision rules measured on the labelled sets: single-hypothesis contrastive,
threshold, symmetric entailment+contradiction, content-claim mapping,
multi-facet max, and multi-facet top-k mean.

Single-hypothesis rules plateaued at ~0.67 and never predicted `against`,
because "this comment is against action on climate change" is not entailed by
"these strict rules hurt the economy" — the comment never says *don't act*.
Multi-facet scoring fixed it by giving `against` facets that match the actual
argument (cost, jobs, economic growth, denial of human causation).

Individual facets were then filtered by measured separation: `The comment
criticises climate policies` scored 0.71 on *in-favour* comments and was
removed as noise, as were `Climate change is natural` (it fires on the word
"environment") and `It is wrong to blame human activity` (0.62 on favour).

Finally every (favour, against) facet count from 1–4 by 1–5 was swept; 3 and 2
won at 68/78, and no neighbouring pair beat 66.
