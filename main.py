"""
Climate-change stance detection for Hindi / Bengali comments.

Classifies a comment as: in_favour | against | neutral

Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
  - mDeBERTa-v3 pre-trained on 100 languages (Hindi + Bengali included)
  - fine-tuned for NLI on data that explicitly covers 'hi' and 'bn'
  - used zero-shot: does the comment entail "supports climate action"?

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

# The claim we test the comment against. English hypotheses work better than
# Hindi/Bengali ones because the model's NLI data originated in English.
HYPOTHESES = {
    "in_favour": "This comment is in favour of taking action on climate change.",
    "against": "This comment is against taking action on climate change.",
    "neutral": "This comment is neutral about climate change.",
}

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
        batch_size: int = 8,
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

    def predict(self, text: str) -> dict:
        return self.predict_many([text])[0]

    def predict_many(self, texts: list[str]) -> list[dict]:
        texts = [t or "" for t in texts]
        if not texts:
            return []

        pairs = [(t, HYPOTHESES[lab]) for t in texts for lab in LABELS]
        logits = self._forward(pairs).reshape(len(texts), len(LABELS), -1)
        probs = torch.softmax(logits, dim=2)

        # Contrastive scoring: how strongly does the comment entail "in favour"
        # and "against"? Whatever is left over is neutral, down-weighted by
        # neutral_scale so that neutral only wins when there is almost no
        # stance evidence at all (otherwise "against" is never predicted).
        p_fav = probs[:, 0, self.ent_idx]
        p_aga = probs[:, 1, self.ent_idx]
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
