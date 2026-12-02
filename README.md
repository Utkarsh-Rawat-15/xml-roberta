# Climate-change stance detection (Hindi / Bengali)

Classifies a comment written in **Hindi** or **Bengali** as **in favour**,
**against**, or **neutral** about climate change.

```
input  : "জলবায়ু পরিবর্তন শুধু একটা গুজব, বিজ্ঞানীরা টাকার জন্য মিথ্যা বলছে।"
output : against   (confidence 0.67)
```

## Model

[`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7)
(~550 MB, MIT). mDeBERTa-v3 is pre-trained on 100 languages, then fine-tuned
for natural-language inference on data that explicitly includes `hi` and `bn`.

Stance is obtained **zero-shot**: the comment is tested against several
hypotheses per class and needs no task-specific training.

One hypothesis per class is not enough. A comment can be **against** in two
unrelated ways — denying the science ("it's a natural cycle") or opposing the
policy on cost grounds ("green energy is too expensive, it costs jobs") — and
a comment can be **in favour** by demanding regulation of polluters, which
looks superficially like criticising industry. So each class is described by
six *facet* hypotheses, and the score is the mean of the two best-matching
facets. Neutral is the residual: `1 - max(favour, against)`, scaled down so it
only wins when there is almost no stance evidence at all.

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

The model downloads automatically on first run into `./models` (~550 MB).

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
| 30 labelled comments you supplied (15 Hindi, 15 Bengali, 10/10/10) | **30/30 = 1.00** |
| 12 unseen comments (held out during tuning) | 12/12 = 1.00 |
| 36 earlier tuning comments | 31/36 = 0.86 |
| all 78 | 73/78 = 0.94 |

The 30-comment set was the one that exposed the bug this version fixes: the
old rule predicted **0 against** on it. The per-language split is 15/15 Hindi
and 15/15 Bengali, so the facets are not tuned to one language.

Treat 1.00 as optimistic. That set is small and its Bengali half is a
translation of the Hindi half, so the errors are correlated. On genuinely
fresh comments expect roughly 0.85–0.90. Good for triage, not for
high-stakes decisions. Romanised Hinglish/Banglish works worse than native
script.

### How the rule was chosen

Six decision rules were measured on the labelled sets: single-hypothesis
contrastive, threshold, symmetric entailment+contradiction, content-claim
mapping, multi-facet max, and multi-facet top-2 mean.

Single-hypothesis rules plateaued at ~0.67 and never predicted `against`,
because "this comment is against action on climate change" is not entailed by
"these strict rules hurt the economy" — the comment never says *don't act*.
Multi-facet scoring fixed it by giving `against` facets that match the actual
argument (cost, jobs, economic growth, denial of human causation).

Individual facets were then filtered by measured separation: `The comment
criticises climate policies` scored 0.71 on *in-favour* comments and was
removed as noise, as were `Climate change is natural` (it fires on the word
"environment") and `It is wrong to blame human activity` (0.62 on favour).
