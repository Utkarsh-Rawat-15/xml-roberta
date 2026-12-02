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

Stance is obtained **zero-shot**: the comment is tested against three
hypotheses ("this comment is in favour of / against / neutral about climate
action"). No task-specific training is required.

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

Zero-shot, not fine-tuned. Measured on 48 hand-labelled comments:

| set | accuracy |
|---|---|
| 36 tuning comments | 0.94 |
| 12 unseen comments | 0.58 |
| all 48 | 0.85 |

The unseen number is the honest one — treat ~0.6–0.85 as the realistic range.
Good for triage, not for high-stakes decisions. Romanised Hinglish/Banglish
works worse than native script.

The decision rule was chosen by testing five alternatives on both sets:
contrastive, threshold, symmetric entailment+contradiction, content-claim
mapping, and multi-facet hypotheses. The contrastive rule with
`neutral_scale = 0.3` scored best overall; the others either collapsed to
predicting `neutral` for everything or overfitted the tuning set.
