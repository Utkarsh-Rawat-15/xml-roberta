"""Simple Streamlit UI for the Hindi/Bengali climate-stance classifier.

Run:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import json

import streamlit as st

from main import StanceClassifier

st.set_page_config(page_title="Climate Stance · Hindi / Bengali", page_icon="🌍", layout="centered")

LABEL_UI = {
    "in_favour": ("✅", "In favour", st.success),
    "against": ("❌", "Against", st.error),
    "neutral": ("➖", "Neutral", st.info),
}

EXAMPLES = {
    "Hindi · favour": "जलवायु परिवर्तन एक वास्तविक संकट है, सरकार को तुरंत कार्बन उत्सर्जन कम करना चाहिए।",
    "Hindi · against": "जलवायु परिवर्तन सिर्फ एक अफवाह है, वैज्ञानिक पैसे के लिए झूठ बोल रहे हैं।",
    "Hindi · neutral": "जलवायु परिवर्तन पर अगले महीने एक सेमिनार आयोजित किया जाएगा।",
    "Bengali · favour": "জলবায়ু পরিবর্তন একটি বাস্তব সংকট, সরকারকে অবিলম্বে কার্বন নিঃসরণ কমাতে হবে।",
    "Bengali · against": "জলবায়ু পরিবর্তন শুধু একটা গুজব, বিজ্ঞানীরা টাকার জন্য মিথ্যা বলছে।",
    "Bengali · neutral": "আগামী মাসে জলবায়ু পরিবর্তন নিয়ে একটি সেমিনার হবে।",
}


@st.cache_resource(show_spinner="Loading the model (first run only)…")
def get_classifier() -> StanceClassifier:
    return StanceClassifier()


def use_example(text: str) -> None:
    st.session_state.comment = text


st.title("🌍 Climate-change stance")
st.caption("Is this Hindi or Bengali comment **in favour**, **against**, or **neutral** about climate change?")

if "comment" not in st.session_state:
    st.session_state.comment = ""

st.text_area("Comment", key="comment", height=130, placeholder="यहाँ हिंदी या बांग्ला में टिप्पणी लिखें…")

st.write("Try an example:")
cols = st.columns(3)
for i, (name, text) in enumerate(EXAMPLES.items()):
    cols[i % 3].button(name, on_click=use_example, args=(text,), use_container_width=True)

if st.button("Classify", type="primary", use_container_width=True):
    text = st.session_state.comment.strip()
    if not text:
        st.warning("Write a comment first.")
    else:
        with st.spinner("Classifying…"):
            result = get_classifier().predict(text)

        icon, name, render = LABEL_UI[result["label"]]
        render(f"{icon} **{name}** — confidence {result['confidence']:.1%}")
        st.caption(f"Detected language: `{result['language']}`")

        st.write("**Scores**")
        for label in ("in_favour", "against", "neutral"):
            score = result["scores"][label]
            st.write(f"{label.replace('_', ' ').title()} — {score:.1%}")
            st.progress(score)

        with st.expander("Raw output"):
            st.code(json.dumps(result, ensure_ascii=False, indent=2), language="json")

st.divider()
st.caption(
    "Model: `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` · "
    "zero-shot NLI, no stance training · accuracy on a small hand-labelled set ≈ 0.6–0.8."
)
