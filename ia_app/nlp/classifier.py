"""NLP text classifier: TF-IDF + explicit dictionaries + sklearn classifiers.

Pipeline: TF-IDF features + dictionary scores → concatenated → classifier.
"""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from scipy.sparse import hstack, csr_matrix

from nlp.dictionaries import extract_dictionary_features, ALL_DICTIONARIES, score_text

CLASSIFIERS = {
    "Naive Bayes": MultinomialNB,
    "Logistic Regression": LogisticRegression,
    "Linear SVM": LinearSVC,
}

CLASSIFIER_PARAMS = {
    "Naive Bayes": {"alpha": 1.0},
    "Logistic Regression": {"C": 1.0, "max_iter": 1000, "random_state": 42},
    "Linear SVM": {"C": 1.0, "random_state": 42},
}

DATASET_TYPE_MAP = {
    "Tech News (4 topics: AI, Cyber, Space, Medicine)": "tech",
    "Product Reviews (positive / negative sentiment)": "sentiment",
    "Email Spam Detection (spam / legitimate)": "spam",
}


def _dict_features_matrix(texts, dataset_type):
    """Build a dense numpy matrix of dictionary scores for all texts."""
    feats = extract_dictionary_features(texts, dataset_type)
    if not feats:
        return np.zeros((len(texts), 1))
    keys = list(feats[0].keys())
    matrix = np.array([[f[k] for k in keys] for f in feats])
    # MinMax scale to [0,1] so NB doesn't get negative values
    matrix = np.clip(matrix, 0, None)
    return matrix, keys


def train_and_evaluate(texts, labels, label_names,
                       classifier_name="Naive Bayes",
                       test_size=0.25,
                       max_features=10000,
                       ngram_min=1, ngram_max=2,
                       seed=42, clf_params=None,
                       dataset_name=""):
    """Train TF-IDF + dictionary classifier and return full metrics.

    Returns:
        dict with accuracy, f1_macro, report, confusion, top_features,
        pipeline artifacts, and dictionary score summary.
    """
    params = dict(CLASSIFIER_PARAMS.get(classifier_name, {}))
    if clf_params:
        params.update(clf_params)

    X_train_txt, X_test_txt, y_train, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=labels
    )

    # ── TF-IDF ───────────────────────────────────────────────────────────────
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(ngram_min, ngram_max),
        sublinear_tf=True,
        strip_accents="unicode",
        analyzer="word",
        stop_words="english",
    )
    X_train_tfidf = vectorizer.fit_transform(X_train_txt)
    X_test_tfidf  = vectorizer.transform(X_test_txt)

    # ── Dictionary features ───────────────────────────────────────────────────
    dataset_type = DATASET_TYPE_MAP.get(dataset_name, "tech")
    train_dict, dict_keys = _dict_features_matrix(X_train_txt, dataset_type)
    test_dict,  _         = _dict_features_matrix(X_test_txt,  dataset_type)

    X_train = hstack([X_train_tfidf, csr_matrix(train_dict)])
    X_test  = hstack([X_test_tfidf,  csr_matrix(test_dict)])

    # ── Classifier ────────────────────────────────────────────────────────────
    clf_cls = CLASSIFIERS[classifier_name]
    clf = clf_cls(**params)
    if classifier_name == "Linear SVM":
        clf = CalibratedClassifierCV(clf, cv=3)

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
    report = classification_report(y_test, y_pred, target_names=label_names, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)

    # ── Top TF-IDF features per class ────────────────────────────────────────
    top_features = {}
    try:
        vocab = vectorizer.get_feature_names_out()
        if hasattr(clf, "feature_log_prob_"):
            coef = clf.feature_log_prob_
        elif hasattr(clf, "coef_"):
            coef = clf.coef_
        elif hasattr(clf, "calibrated_classifiers_"):
            coef = clf.calibrated_classifiers_[0].estimator.coef_
        else:
            coef = None

        if coef is not None:
            for ci in range(coef.shape[0]):
                # Only TF-IDF part (first max_features columns)
                tfidf_coef = coef[ci][:len(vocab)]
                top_idx = np.argsort(tfidf_coef)[-15:][::-1]
                name = label_names[ci] if ci < len(label_names) else str(ci)
                top_features[name] = [(vocab[i], float(tfidf_coef[i])) for i in top_idx]
    except Exception:
        pass

    # ── Dictionary score summary (average per class) ──────────────────────────
    dict_summary = {}
    for ci, cls_name in enumerate(label_names):
        cls_texts = [t for t, l in zip(list(X_train_txt), y_train) if l == ci]
        if cls_texts:
            feats = extract_dictionary_features(cls_texts, dataset_type)
            avg = {k: float(np.mean([f[k] for f in feats])) for k in feats[0]}
            dict_summary[cls_name] = avg

    return {
        "vectorizer": vectorizer,
        "clf": clf,
        "accuracy": acc,
        "f1_macro": f1,
        "report": report,
        "confusion": cm,
        "label_names": label_names,
        "test_texts": list(X_test_txt),
        "test_labels": list(y_test),
        "pred_labels": list(y_pred),
        "top_features": top_features,
        "dict_keys": dict_keys,
        "dict_summary": dict_summary,
        "dataset_type": dataset_type,
    }


def predict_single(result, text, label_names):
    """Predict label for a single text using fitted vectorizer + clf."""
    from nlp.dictionaries import extract_dictionary_features
    vectorizer = result["vectorizer"]
    clf        = result["clf"]
    dataset_type = result.get("dataset_type", "tech")

    tfidf = vectorizer.transform([text])
    d_feat, _ = _dict_features_matrix([text], dataset_type)
    X = hstack([tfidf, csr_matrix(d_feat)])

    pred = clf.predict(X)[0]
    label = label_names[pred] if pred < len(label_names) else str(pred)

    probs = []
    confidence = 1.0
    try:
        prob_arr = clf.predict_proba(X)[0]
        probs = [(label_names[i], float(p)) for i, p in enumerate(prob_arr)]
        confidence = float(prob_arr[pred])
    except Exception:
        pass

    return {"label": label, "confidence": confidence, "probabilities": probs}
