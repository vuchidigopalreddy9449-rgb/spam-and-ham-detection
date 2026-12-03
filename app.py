"""Naive Bayes spam classifier: Streamlit demo.
BY M VENKAT NAIK, LinkedIn, Bytexl
"""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


# ---------- Configuration ----------
DATA_PATH = Path(__file__).parent / "data" / "emails.csv"
BYLINE = "BY M VENKAT NAIK, LinkedIn, Bytexl"

st.set_page_config(
    page_title="Naive Bayes Spam Classifier",
    page_icon="📧",
    layout="wide",
)


# ---------- Load Dataset ----------
@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


# ---------- Train Model ----------
def train(df, test_size, alpha, seed):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=seed,
        stratify=df["label"],
    )

    vectorizer = CountVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)

    model = MultinomialNB(alpha=alpha)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(vectorizer.transform(X_test))

    return vectorizer, model, y_test, y_pred


# ---------- Main ----------
try:
    df = load_data()
except FileNotFoundError:
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info("Make sure your project contains: data/emails.csv")
    st.stop()


# Check required columns
required_columns = {"text", "label"}

if not required_columns.issubset(df.columns):
    st.error(
        "The CSV file must contain these columns: "
        "`text` and `label`."
    )
    st.stop()


# Remove missing values
df = df.dropna(subset=["text", "label"]).copy()

# Convert text to string
df["text"] = df["text"].astype(str)
df["label"] = df["label"].astype(str).str.lower()


# ---------- Sidebar ----------
st.sidebar.header("Model settings")

test_size = st.sidebar.slider(
    "Test set size",
    min_value=0.1,
    max_value=0.5,
    value=0.25,
    step=0.05,
)

alpha = st.sidebar.slider(
    "Laplace smoothing (alpha)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1,
)

seed = st.sidebar.number_input(
    "Random seed",
    min_value=0,
    max_value=999,
    value=42,
    step=1,
)

st.sidebar.markdown("---")
st.sidebar.caption(BYLINE)


# ---------- Train ----------
vec, model, y_test, y_pred = train(
    df,
    test_size,
    alpha,
    int(seed),
)


# ---------- Header ----------
st.title("📧 Naive Bayes Spam Classifier")

st.caption(
    "Classify an email as spam or ham using "
    "P(C|X) ∝ P(C) · ∏ P(word | C)"
)


tab_data, tab_eval, tab_predict = st.tabs(
    ["1. Dataset", "2. Train & Evaluate", "3. Predict"]
)


# ==========================================================
# TAB 1: DATASET
# ==========================================================
with tab_data:

    c1, c2 = st.columns([2, 1])

    with c1:
        st.dataframe(
            df,
            use_container_width=True,
            height=380,
        )

    with c2:
        st.metric("Total emails", len(df))
        st.bar_chart(df["label"].value_counts())


# ==========================================================
# TAB 2: TRAIN & EVALUATE
# ==========================================================
with tab_eval:

    acc = accuracy_score(y_test, y_pred)

    m1, m2, m3 = st.columns(3)

    m1.metric("Accuracy", f"{acc:.0%}")

    m2.metric(
        "Training emails",
        len(df) - len(y_test),
    )

    m3.metric(
        "Vocabulary size",
        len(vec.vocabulary_),
    )

    # ---------- Confusion Matrix ----------
    st.subheader("Confusion matrix")

    labels = ["ham", "spam"]

    cm = pd.DataFrame(
        confusion_matrix(
            y_test,
            y_pred,
            labels=labels,
        ),
        index=["Actual ham", "Actual spam"],
        columns=["Predicted ham", "Predicted spam"],
    )

    st.table(cm)

    # ---------- Classification Report ----------
    st.subheader("Classification report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )

    st.dataframe(
        pd.DataFrame(report).T.round(2),
        use_container_width=True,
    )

    # ---------- Class Priors ----------
    st.subheader("Class priors P(C)")

    priors = pd.Series(
        model.class_log_prior_,
        index=model.classes_,
    ).apply(lambda x: round(2.718281828 ** x, 3))

    st.write(priors.to_frame("prior").T)


# ==========================================================
# TAB 3: PREDICT
# ==========================================================
with tab_predict:

    examples = {
        "Spam-like": "free offer win cash now",
        "Ham-like": "project meeting tomorrow",
        "Custom": "",
    }

    choice = st.radio(
        "Try an example or write your own",
        list(examples.keys()),
        horizontal=True,
    )

    default_text = examples[choice] or "free offer"

    text = st.text_area(
        "Email text",
        value=default_text,
        height=100,
    )

    if text.strip():

        # Transform input text
        X_new = vec.transform([text])

        # Prediction
        pred = model.predict(X_new)[0]

        # Probability
        proba = pd.Series(
            model.predict_proba(X_new)[0],
            index=model.classes_,
        )

        # ---------- Prediction Result ----------
        if pred == "spam":

            st.error(
                f"Prediction: SPAM "
                f"({proba.get('spam', 0):.1%} confidence)"
            )

        else:

            st.success(
                f"Prediction: HAM, not spam "
                f"({proba.get('ham', 0):.1%} confidence)"
            )

        left, right = st.columns(2)

        # ---------- Posterior Probability ----------
        with left:

            st.subheader("Posterior probability")

            st.bar_chart(proba)

        # ---------- Word Likelihoods ----------
        with right:

            st.subheader("Word likelihoods P(word | class)")

            # CountVectorizer tokenizes words, so use the same
            # tokenizer to avoid mismatches.
            analyzer = vec.build_analyzer()
            input_words = analyzer(text)

            words = [
                w
                for w in dict.fromkeys(input_words)
                if w in vec.vocabulary_
            ]

            unknown = [
                w
                for w in dict.fromkeys(input_words)
                if w not in vec.vocabulary_
            ]

            if words:

                rows = []

                for word in words:

                    idx = vec.vocabulary_[word]

                    row = {
                        "word": word
                    }

                    for i, class_name in enumerate(model.classes_):

                        probability = (
                            2.718281828
                            ** model.feature_log_prob_[i, idx]
                        )

                        row[class_name] = round(
                            probability,
                            4,
                        )

                    rows.append(row)

                st.dataframe(
                    pd.DataFrame(rows).set_index("word"),
                    use_container_width=True,
                )

            else:
                st.info(
                    "No words from this email were found "
                    "in the training vocabulary."
                )

            if unknown:
                st.caption(
                    "Ignored (not in training vocabulary): "
                    + ", ".join(unknown)
                )


# ---------- Footer ----------
st.markdown("---")
st.caption(BYLINE)
