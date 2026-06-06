"""Explicit word dictionaries for NLP classification.

Three domain-specific lexicons used for dictionary-based feature extraction
alongside TF-IDF. Each dictionary maps words to a sentiment/category weight.
"""

# ── Sentiment dictionaries ────────────────────────────────────────────────────

POSITIVE_WORDS = {
    "excellent": 2.0, "outstanding": 2.0, "superb": 2.0, "fantastic": 1.8,
    "wonderful": 1.8, "amazing": 1.8, "brilliant": 1.8, "perfect": 1.8,
    "love": 1.5, "loved": 1.5, "great": 1.5, "best": 1.5, "awesome":1.5,
    "good": 1.2, "nice": 1.2, "happy": 1.2, "pleased": 1.2, "satisfied": 1.2,
    "recommend": 1.3, "recommended": 1.3, "quality": 1.2, "reliable": 1.2,
    "durable": 1.2, "sturdy": 1.2, "impressive": 1.5, "exceeded": 1.5,
    "flawless": 1.8, "works": 1.0, "smooth": 1.0, "fast": 1.0, "quick": 1.0,
    "easy": 1.0, "comfortable": 1.2, "efficient": 1.2, "value": 1.0,
    "worth": 1.0, "solid": 1.0, "beautiful": 1.2, "elegant": 1.2,
    "premium": 1.3, "professional": 1.2, "helpful": 1.2, "useful": 1.2,
    "convenient": 1.0, "accurate": 1.2, "powerful": 1.2, "responsive": 1.2,
}

NEGATIVE_WORDS = {
    "terrible": 2.0, "horrible": 2.0, "awful": 2.0, "dreadful": 2.0,
    "atrocious": 2.0, "abysmal": 2.0, "worthless": 1.8, "useless": 1.8,
    "broken": 1.8, "defective": 1.8, "faulty": 1.8, "cheap": 1.5,
    "disappointed": 1.5, "disappointing": 1.5, "waste": 1.5, "poor": 1.5,
    "bad": 1.2, "worst": 1.8, "hate": 1.5, "hated": 1.5, "avoid": 1.3,
    "return": 1.2, "returned": 1.2, "refund": 1.3, "broke": 1.5,
    "stopped": 1.2, "failed": 1.3, "failure": 1.3, "problem": 1.2,
    "issue": 1.0, "issues": 1.0, "problems": 1.2, "slow": 1.0,
    "difficult": 1.0, "flimsy": 1.3, "fragile": 1.2, "misleading": 1.5,
    "overpriced": 1.3, "expensive": 1.0, "uncomfortable": 1.2, "noisy": 1.0,
    "unreliable": 1.5, "inaccurate": 1.3, "weak": 1.0, "scratched": 1.2,
}

# ── Spam dictionaries ─────────────────────────────────────────────────────────

SPAM_WORDS = {
    "free": 2.0, "winner": 2.0, "won": 1.8, "prize": 2.0, "congratulations": 1.8,
    "urgent": 1.8, "click": 1.5, "offer": 1.3, "limited": 1.3, "exclusive": 1.2,
    "guaranteed": 1.8, "cash": 1.5, "money": 1.3, "earn": 1.5, "income": 1.3,
    "investment": 1.2, "profit": 1.3, "discount": 1.2, "sale": 1.0, "buy": 1.0,
    "order": 1.0, "subscribe": 1.2, "unsubscribe": 1.3, "claim": 1.5,
    "selected": 1.3, "approved": 1.3, "loan": 1.5, "credit": 1.3, "card": 1.0,
    "account": 1.2, "verify": 1.5, "suspended": 1.8, "compromised": 1.8,
    "password": 1.3, "bank": 1.3, "paypal": 1.5, "amazon": 1.0, "gift": 1.3,
    "reward": 1.5, "bonus": 1.3, "miracle": 1.8, "secret": 1.5, "revealed": 1.3,
    "expire": 1.5, "expires": 1.5, "notice": 1.3, "final": 1.3, "act": 1.2,
    "now": 1.0, "tonight": 1.3, "today": 1.0, "immediately": 1.5, "singles": 1.8,
}

HAM_WORDS = {
    "meeting": 1.5, "agenda": 1.5, "report": 1.3, "review": 1.2, "schedule": 1.3,
    "project": 1.2, "team": 1.2, "deadline": 1.3, "attached": 1.3, "document": 1.2,
    "presentation": 1.3, "conference": 1.3, "call": 1.0, "availability": 1.3,
    "invoice": 1.5, "budget": 1.3, "proposal": 1.3, "feedback": 1.2, "draft": 1.2,
    "approved": 1.0, "updated": 1.0, "shared": 1.0, "folder": 1.2, "drive": 1.0,
    "deployment": 1.5, "staging": 1.5, "production": 1.3, "server": 1.2, "api": 1.5,
    "request": 1.2, "timesheet": 1.5, "payroll": 1.5, "leave": 1.3, "hr": 1.5,
    "onboarding": 1.5, "documentation": 1.3, "training": 1.2, "standup": 1.5,
    "sprint": 1.5, "kanban": 1.5, "ticket": 1.3, "issue": 1.0, "branch": 1.2,
    "merge": 1.3, "pipeline": 1.3, "repository": 1.3, "commit": 1.3,
}

# ── Tech topic dictionaries ───────────────────────────────────────────────────

AI_WORDS = {
    "neural": 2.0, "network": 1.5, "machine": 1.5, "learning": 1.5, "deep": 1.5,
    "model": 1.3, "training": 1.3, "dataset": 1.5, "algorithm": 1.2, "ai": 2.0,
    "transformer": 2.0, "attention": 1.5, "embedding": 1.8, "gradient": 1.8,
    "backpropagation": 2.0, "convolutional": 2.0, "recurrent": 1.8, "lstm": 2.0,
    "gpt": 2.0, "llm": 2.0, "inference": 1.5, "accuracy": 1.3, "overfitting": 1.8,
    "dropout": 1.8, "batch": 1.3, "epoch": 1.8, "loss": 1.3, "optimizer": 1.5,
    "classification": 1.3, "regression": 1.3, "clustering": 1.5, "reinforcement": 1.8,
}

CYBER_WORDS = {
    "ransomware": 2.0, "malware": 2.0, "vulnerability": 2.0, "exploit": 1.8,
    "phishing": 2.0, "breach": 1.8, "firewall": 1.8, "encryption": 1.8,
    "authentication": 1.8, "password": 1.5, "attack": 1.5, "hacker": 1.8,
    "security": 1.3, "threat": 1.5, "intrusion": 1.8, "botnet": 2.0,
    "zero-day": 2.0, "cve": 2.0, "patch": 1.5, "penetration": 1.8,
    "injection": 1.8, "ddos": 2.0, "backdoor": 2.0, "trojan": 2.0, "virus": 1.5,
    "incident": 1.5, "forensics": 1.8, "honeypot": 2.0, "vpn": 1.5, "ssl": 1.5,
}

SPACE_WORDS = {
    "rocket": 2.0, "orbit": 2.0, "satellite": 1.8, "astronaut": 2.0, "nasa": 2.0,
    "spacecraft": 2.0, "launch": 1.5, "telescope": 1.8, "galaxy": 1.8, "star": 1.3,
    "planet": 1.5, "mars": 2.0, "moon": 1.5, "solar": 1.3, "gravitational": 1.8,
    "blackhole": 2.0, "supernova": 2.0, "exoplanet": 2.0, "asteroid": 1.8,
    "comet": 1.8, "payload": 1.8, "thrust": 1.5, "propulsion": 1.8, "mission": 1.3,
    "nasa": 2.0, "esa": 2.0, "spacex": 2.0, "hubble": 2.0, "webb": 1.8,
}

MEDICINE_WORDS = {
    "clinical": 1.8, "trial": 1.5, "patient": 1.5, "drug": 1.5, "vaccine": 1.8,
    "therapy": 1.5, "diagnosis": 1.8, "surgery": 1.8, "cancer": 1.8, "tumor": 1.8,
    "gene": 1.8, "dna": 1.8, "crispr": 2.0, "antibody": 1.8, "immune": 1.5,
    "pathogen": 1.8, "virus": 1.3, "bacteria": 1.5, "antibiotic": 1.8,
    "mri": 2.0, "ecg": 2.0, "biopsy": 2.0, "biomarker": 2.0, "genome": 1.8,
    "randomized": 1.5, "placebo": 1.8, "dosage": 1.5, "pharmacological": 2.0,
    "epidemiology": 2.0, "prognosis": 1.8, "symptom": 1.5, "chronic": 1.5,
}

# ── Registry ──────────────────────────────────────────────────────────────────

ALL_DICTIONARIES = {
    "positive_sentiment": POSITIVE_WORDS,
    "negative_sentiment": NEGATIVE_WORDS,
    "spam_indicators":    SPAM_WORDS,
    "ham_indicators":     HAM_WORDS,
    "ai_tech":            AI_WORDS,
    "cybersecurity":      CYBER_WORDS,
    "space":              SPACE_WORDS,
    "medicine":           MEDICINE_WORDS,
}


def score_text(text: str, dictionary: dict) -> float:
    """Score a text against a word dictionary.

    Args:
        text: Input string (lowercased internally).
        dictionary: {word: weight} mapping.

    Returns:
        Sum of weights for matched words (normalized by text length).
    """
    words = text.lower().split()
    if not words:
        return 0.0
    score = sum(dictionary.get(w.strip(".,!?;:\"'()[]"), 0.0) for w in words)
    return score / len(words)


def extract_dictionary_features(texts: list, dataset_type: str) -> list:
    """Extract dictionary-based feature vectors for a list of texts.

    Args:
        texts: List of raw strings.
        dataset_type: One of 'sentiment', 'spam', 'tech'.

    Returns:
        List of feature dicts, one per text.
    """
    features = []
    for text in texts:
        if dataset_type == "sentiment":
            feat = {
                "dict_positive": score_text(text, POSITIVE_WORDS),
                "dict_negative": score_text(text, NEGATIVE_WORDS),
                "dict_sentiment_ratio": (
                    score_text(text, POSITIVE_WORDS) /
                    (score_text(text, NEGATIVE_WORDS) + 1e-6)
                ),
            }
        elif dataset_type == "spam":
            feat = {
                "dict_spam":  score_text(text, SPAM_WORDS),
                "dict_ham":   score_text(text, HAM_WORDS),
                "dict_spam_ratio": (
                    score_text(text, SPAM_WORDS) /
                    (score_text(text, HAM_WORDS) + 1e-6)
                ),
            }
        else:  # tech
            feat = {
                "dict_ai":     score_text(text, AI_WORDS),
                "dict_cyber":  score_text(text, CYBER_WORDS),
                "dict_space":  score_text(text, SPACE_WORDS),
                "dict_med":    score_text(text, MEDICINE_WORDS),
            }
        features.append(feat)
    return features
