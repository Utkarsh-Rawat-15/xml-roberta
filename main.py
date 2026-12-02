"""
Climate-change stance detection for Hindi / Bengali comments.

Classifies a comment as: in_favour | against | neutral

Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
  - mDeBERTa-v3 pre-trained on 100 languages (Hindi + Bengali included)
  - fine-tuned for NLI on data that explicitly covers 'hi' and 'bn'
  - used zero-shot, no training on your data

Install once:
    python -m venv .venv
    .venv\\Scripts\\python.exe -m pip install "torch<2.7" transformers==4.46.3 sentencepiece

Run:
    python main.py "जलवायु परिवर्तन एक संकट है"
    python main.py --file comments.txt
    echo "জলবায়ু পরিবর্তন শুধু গুজব" | python main.py

From Python:
    from main import StanceClassifier
    clf = StanceClassifier()
    clf.predict("জলবায়ু পরিবর্তন একটি বাস্তব সংকট")
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
MODEL_DIR = Path(__file__).resolve().parent / "models"

LABELS = ("in_favour", "against", "neutral")

# One hypothesis per class is not enough. "Against" in particular covers two
# very different stances:
#   - denial          ("it's a natural cycle, not our fault")
#   - cost opposition ("green policy is too expensive / costs jobs / hurts growth")
# A comment can also be "in favour" by demanding regulation of polluters rather
# than by praising climate policy. So each class is described by several
# *facets*, and a comment's score for a class is the mean of its two
# best-matching facets.
#
# The facets below were filtered by measured separation, not intuition, and
# trimmed for speed: every pair costs a model forward pass, so 9 pairs (instead
# of 14) is ~1.5x faster at the same accuracy on the labelled set. Facets that
# fired on the wrong class were dropped — "The comment criticises climate
# policies" scored 0.71 on *in-favour* comments, and "Environmental regulations
# burden businesses" fired at 0.98 on "the government should cut emissions".
#
# Facets are in English on purpose: the model's NLI training data is mostly
# English, and English hypotheses measurably beat Hindi/Bengali ones.
#
# Neutral is deliberately absent: it is the residual class, scored as
# 1 - max(favour, against) and scaled by neutral_scale. Giving neutral its own
# hypothesis ("this comment is neutral") makes it fire on almost everything,
# because that claim is vague enough to be entailed by any on-topic comment.
HYPOTHESES = {
    "in_favour": [
        "The comment supports climate action.",
        "We must take strong action on climate change.",
        "We should invest in renewable energy.",
        "The government should regulate polluting industries.",
    ],
    "against": [
        "Climate change is natural.",
        "Climate policies hurt economic growth.",
        "Climate policies cost jobs.",
        "Climate policies are too expensive.",
        "Environmental laws hurt small businesses and farmers.",
    ],
}

# How many of a class's best facets to average. Two is a good compromise:
# a plain max is noisy (one lucky facet decides the label), while averaging all
# facets buries a single strong signal.
FACETS_PER_CLASS = 2

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_BENGALI = re.compile(r"[\u0980-\u09FF]")


def detect_language(text: str) -> str:
    """Return 'hi', 'bn' or 'other' based on the script used."""
    dev = len(_DEVANAGARI.findall(text))
    ben = len(_BENGALI.findall(text))
    if ben >= 2 and ben > dev:
        return "bn"
    if dev >= 2:
        return "hi"
    return "other"


class StanceClassifier:
    def __init__(
        self,
        model_name: str = MODEL_NAME,
        cache_dir: str | Path | None = MODEL_DIR,
        device: str | None = None,
        batch_size: int = 16,
        neutral_scale: float = 0.3,
    ) -> None:
        self.batch_size = batch_size
        self.neutral_scale = neutral_scale
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=str(cache_dir) if cache_dir else None
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, cache_dir=str(cache_dir) if cache_dir else None
        )
        self.model.to(self.device).eval()

        # Read the class order from the checkpoint instead of assuming it.
        id2label = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        self.ent_idx = next((i for i, n in id2label.items() if n.startswith("entail")), 0)

        # Results are pure functions of the text, so remember them. This makes
        # repeated comments (and re-clicking Classify) free.
        self._cache: dict[str, dict] = {}

    def _forward(self, pairs: list[tuple[str, str]]) -> torch.Tensor:
        chunks = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start : start + self.batch_size]
            enc = self.tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation=True,
                max_length=256,
                padding=True,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                chunks.append(self.model(**enc).logits.float().cpu())
        return torch.cat(chunks, dim=0) if chunks else torch.zeros((0, 3))

    def _class_evidence(self, probs: torch.Tensor, text_count: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Collapse per-facet entailment probabilities into one score per class.

        `probs` holds one row per (text, hypothesis) pair, ordered text-major and,
        within each text, all favour facets followed by all against facets.
        """
        n_fav = len(HYPOTHESES["in_favour"])
        n_aga = len(HYPOTHESES["against"])
        k = FACETS_PER_CLASS

        table = probs.reshape(text_count, n_fav + n_aga)
        fav = table[:, :n_fav].topk(min(k, n_fav), dim=1).values.mean(dim=1)
        aga = table[:, n_fav:].topk(min(k, n_aga), dim=1).values.mean(dim=1)
        return fav, aga

    def predict(self, text: str) -> dict:
        return self.predict_many([text])[0]

    def predict_many(self, texts: list[str]) -> list[dict]:
        texts = [t or "" for t in texts]
        if not texts:
            return []

        # Only score texts we have not seen before; duplicates within one call
        # are collapsed too.
        todo = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if todo:
            for text, result in zip(todo, self._score(todo)):
                self._cache[text] = result
        return [self._cache[t] for t in texts]

    def _score(self, texts: list[str]) -> list[dict]:
        pairs = [
            (text, hypothesis)
            for text in texts
            for label in ("in_favour", "against")
            for hypothesis in HYPOTHESES[label]
        ]
        logits = self._forward(pairs)
        probs = torch.softmax(logits, dim=1)[:, self.ent_idx]
        p_fav, p_aga = self._class_evidence(probs, len(texts))

        # Contrastive scoring: how strongly does the comment entail "in favour"
        # and "against"? Whatever is left over is neutral, down-weighted by
        # neutral_scale so that neutral only wins when there is almost no
        # stance evidence at all. Without the down-weighting, neutral wins by
        # default and "against" is never predicted.
        p_neu = torch.clamp(1.0 - torch.maximum(p_fav, p_aga), min=0.0) * self.neutral_scale

        results = []
        for i, text in enumerate(texts):
            scores = {
                "in_favour": float(p_fav[i]),
                "against": float(p_aga[i]),
                "neutral": float(p_neu[i]),
            }
            total = sum(scores.values()) or 1.0
            scores = {k: v / total for k, v in scores.items()}
            label = max(scores, key=scores.get)
            results.append(
                {
                    "text": text,
                    "language": detect_language(text),
                    "label": label,
                    "confidence": round(scores[label], 4),
                    "scores": {k: round(v, 4) for k, v in scores.items()},
                    # Raw stance evidence before the neutral weighting. Lets a
                    # caller re-decide at a different neutral_scale without
                    # running the model again.
                    "evidence": {
                        "favour": round(float(p_fav[i]), 4),
                        "against": round(float(p_aga[i]), 4),
                    },
                }
            )
        return results


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="Hindi/Bengali climate stance classifier")
    ap.add_argument("text", nargs="?", help="comment to classify (or pipe it via stdin)")
    ap.add_argument("--file", help="text file, one comment per line")
    ap.add_argument("--pretty", action="store_true", help="readable output instead of JSON")
    args = ap.parse_args()

    if args.file:
        texts = [ln.strip() for ln in Path(args.file).read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
    elif args.text:
        texts = [args.text]
    elif not sys.stdin.isatty():
        texts = [ln.strip() for ln in sys.stdin.read().splitlines() if ln.strip()]
    else:
        ap.error("give a comment, --file, or pipe text on stdin")

    clf = StanceClassifier()
    results = clf.predict_many(texts)

    if args.pretty:
        for r in results:
            s = r["scores"]
            print(
                f"[{r['label']:>9}] conf={r['confidence']:.2f} "
                f"(fav={s['in_favour']:.2f} aga={s['against']:.2f} neu={s['neutral']:.2f}) "
                f"lang={r['language']}\n    {r['text']}"
            )
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
