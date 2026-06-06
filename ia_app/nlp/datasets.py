"""NLP dataset loaders — three self-contained English text classification datasets.

All datasets are generated deterministically from fixed seeds.
No internet access required. Each dataset represents a realistic NLP task:

1. Tech News — 4-class topic classification (AI, Cybersecurity, Space, Medicine)
2. Sentiment Reviews — binary sentiment (positive / negative product reviews)
3. Spam Detector — binary spam detection (spam / legitimate email)
"""

import random
import numpy as np


_AI_SENTENCES = [
    "The neural network achieved state-of-the-art accuracy on the benchmark dataset.",
    "Researchers trained a large language model on trillions of tokens.",
    "The transformer architecture revolutionized natural language processing.",
    "Deep learning models require substantial computational resources for training.",
    "Reinforcement learning agents learned to play games at superhuman levels.",
    "The attention mechanism allows models to focus on relevant input parts.",
    "Convolutional networks excel at image recognition and computer vision tasks.",
    "Gradient descent optimizes model parameters during the training process.",
    "The chatbot generates coherent and contextually relevant responses.",
    "Overfitting occurs when the model memorizes training data rather than generalizing.",
    "Transfer learning enables reuse of pretrained models for new tasks.",
    "The embedding layer maps discrete tokens to dense vector representations.",
    "Autonomous vehicles use computer vision and sensor fusion for navigation.",
    "Generative adversarial networks can create realistic synthetic images.",
    "The model was fine-tuned on domain-specific data to improve performance.",
    "Backpropagation computes gradients for all parameters in the network.",
    "Dropout regularization reduces overfitting in deep neural networks.",
    "Batch normalization stabilizes and accelerates the training of deep models.",
    "Federated learning trains models across distributed devices without sharing data.",
    "The softmax function converts raw scores into class probabilities.",
    "Recurrent networks process sequential data such as speech and text.",
    "Hyperparameter tuning significantly impacts final model accuracy.",
    "The model achieved 97% accuracy on the held-out test set.",
    "Knowledge distillation compresses large models into smaller deployable ones.",
    "Explainable AI techniques help understand model decision-making processes.",
]

_CYBER_SENTENCES = [
    "The ransomware encrypted all files on the corporate network within minutes.",
    "Security researchers discovered a zero-day vulnerability in the operating system.",
    "Two-factor authentication significantly reduces the risk of account compromise.",
    "The firewall blocked thousands of intrusion attempts from overseas IP addresses.",
    "Penetration testers identified SQL injection vulnerabilities in the web application.",
    "The phishing email impersonated a trusted financial institution to steal credentials.",
    "Encryption protects data at rest and in transit from unauthorized access.",
    "The incident response team contained the breach within four hours of detection.",
    "Password managers generate and store strong unique passwords for each service.",
    "A denial-of-service attack flooded the server with millions of requests per second.",
    "Security audits revealed misconfigured cloud storage buckets exposing customer data.",
    "The malware used steganography to hide command-and-control communications.",
    "Network segmentation limits lateral movement after an initial compromise.",
    "The vulnerability scanner detected outdated software with known CVEs.",
    "Multi-factor authentication was bypassed using a SIM-swapping attack.",
    "The threat actor exfiltrated gigabytes of intellectual property over six months.",
    "Patch management ensures systems are protected against newly disclosed vulnerabilities.",
    "The honeypot attracted and logged attacker techniques for threat intelligence.",
    "Endpoint detection software identified anomalous process behavior in real time.",
    "Certificate pinning prevents man-in-the-middle attacks on mobile applications.",
    "The botnet comprised millions of compromised IoT devices worldwide.",
    "Social engineering exploits human psychology rather than technical vulnerabilities.",
    "Data loss prevention tools monitor and block unauthorized file transfers.",
    "Bug bounty programs incentivize ethical hackers to report security flaws.",
    "Zero trust architecture requires continuous verification of all network traffic.",
]

_SPACE_SENTENCES = [
    "The rocket successfully delivered the payload to geostationary orbit.",
    "Astronomers detected gravitational waves from a binary black hole merger.",
    "The Mars rover collected rock samples for future return to Earth.",
    "The James Webb Space Telescope captured infrared images of distant galaxies.",
    "Astronauts conducted a six-hour spacewalk to repair the solar panels.",
    "The exoplanet lies within the habitable zone of its host star.",
    "Mission control confirmed the spacecraft entered lunar orbit as planned.",
    "The Hubble Space Telescope observed a supernova explosion in a nearby galaxy.",
    "Liquid hydrogen and oxygen power the main engines of the launch vehicle.",
    "Radio signals from the probe take 22 hours to reach Earth from deep space.",
    "The satellite constellation provides global broadband internet coverage.",
    "Scientists analyzed isotopic ratios in a meteorite to determine its age.",
    "The lunar lander touched down within 50 meters of the target coordinates.",
    "Solar wind particles interact with Earth magnetosphere to produce auroras.",
    "The telescope detected water vapor in the atmosphere of an exoplanet.",
    "Reusable rocket stages landed safely back at the launch site after separation.",
    "The space station crew performed experiments on crystal growth in microgravity.",
    "Astronomers observed the expansion rate of the universe using type Ia supernovae.",
    "The ion propulsion system provides continuous thrust over long mission durations.",
    "Planetary scientists mapped the subsurface ocean beneath Europa ice shell.",
    "The comet tail stretched millions of kilometers as it approached the Sun.",
    "Solar panels convert sunlight into electricity to power spacecraft systems.",
    "The launch window lasts only a few minutes due to orbital mechanics constraints.",
    "Ground-based radar tracked the asteroid trajectory to assess impact risk.",
    "The deep space network maintains communication with interplanetary probes.",
]

_MEDICINE_SENTENCES = [
    "The clinical trial showed a statistically significant reduction in tumor size.",
    "Researchers identified a genetic mutation associated with increased cancer risk.",
    "The vaccine produced robust antibody responses in phase three trials.",
    "MRI scans revealed lesions consistent with multiple sclerosis in the brain.",
    "The antibiotic-resistant bacteria required a combination therapy to eradicate.",
    "Surgeons performed a minimally invasive procedure using robotic assistance.",
    "The drug targets a specific receptor to reduce inflammation without side effects.",
    "Blood pressure was successfully managed with lifestyle changes and medication.",
    "The pathologist analyzed biopsy samples to confirm the diagnosis.",
    "Gene therapy corrected a hereditary disorder affecting the immune system.",
    "Epidemiologists tracked the spread of the virus through contact tracing.",
    "The screening program detected early-stage cancers in asymptomatic patients.",
    "Telemedicine consultations expanded access to specialist care in rural areas.",
    "The biomarker panel predicted patient response to immunotherapy treatment.",
    "Cardiac rehabilitation reduced readmission rates following heart surgery.",
    "CRISPR gene editing corrected a single nucleotide mutation in patient cells.",
    "The prosthetic limb uses electromyography to interpret muscle signals.",
    "Mental health interventions reduced depression scores after eight weeks.",
    "The randomized controlled trial enrolled 12000 participants across 40 sites.",
    "Precision medicine tailors treatment based on each patient genetic profile.",
    "The hospital implemented hand hygiene protocols to reduce infection rates.",
    "Stem cell transplantation offered a potential cure for certain blood disorders.",
    "The diagnostic algorithm flagged abnormal ECG patterns for physician review.",
    "Longitudinal studies followed cohorts for decades to identify risk factors.",
    "The drug passed safety trials and received regulatory approval for clinical use.",
]


def _generate_tech_news(n_samples, seed):
    rng = random.Random(seed)
    categories = [
        ("Artificial Intelligence", _AI_SENTENCES),
        ("Cybersecurity", _CYBER_SENTENCES),
        ("Space Exploration", _SPACE_SENTENCES),
        ("Medical Research", _MEDICINE_SENTENCES),
    ]
    label_names = [c[0] for c in categories]
    texts, labels = [], []
    per_class = n_samples // 4
    for ci, (_, sentences) in enumerate(categories):
        for _ in range(per_class):
            n_sents = rng.randint(2, 5)
            chosen = rng.choices(sentences, k=n_sents)
            texts.append(" ".join(chosen))
            labels.append(ci)
    combined = list(zip(texts, labels))
    rng.shuffle(combined)
    texts, labels = zip(*combined)
    return list(texts), list(labels), label_names


_POS_PHRASES = [
    "absolutely loved", "highly recommend", "exceeded my expectations",
    "fantastic quality", "works perfectly", "very satisfied", "great value",
    "excellent product", "outstanding performance", "very happy with",
    "five stars", "best purchase", "incredibly useful", "well worth it",
    "amazing experience", "top notch", "superb build quality",
]
_NEG_PHRASES = [
    "completely disappointed", "waste of money", "stopped working after",
    "terrible quality", "do not buy", "very unhappy", "fell apart",
    "misleading description", "arrived broken", "absolute rubbish",
    "one star", "worst purchase", "totally useless", "not worth it",
    "horrible experience", "poor build quality", "returned immediately",
]
_PRODUCTS = [
    "this laptop", "the headphones", "this coffee maker", "the phone case",
    "this blender", "the running shoes", "this camera", "the bluetooth speaker",
    "this keyboard", "the backpack", "this monitor", "the smartwatch",
]
_POS_TAILS = [
    "Will definitely purchase from this brand again.",
    "I recommend it to anyone looking for a reliable option.",
    "Delivery was fast and packaging was secure.",
    "Setup was straightforward and instructions were clear.",
    "It has been running flawlessly for three months.",
    "Battery life is impressive and charging is very quick.",
    "Durability is excellent even with daily heavy use.",
]
_NEG_TAILS = [
    "Customer service was unhelpful and dismissive.",
    "I had to return it within the first week.",
    "The product looks nothing like the photos.",
    "It broke down after only two weeks of normal use.",
    "I wasted hours trying to make it work at all.",
    "The materials feel cheap and poorly assembled.",
    "I am requesting a full refund immediately.",
]


def _generate_sentiment(n_samples, seed):
    rng = random.Random(seed)
    texts, labels = [], []
    half = n_samples // 2
    for _ in range(half):
        text = f"I {rng.choice(_POS_PHRASES)} {rng.choice(_PRODUCTS)}. {rng.choice(_POS_TAILS)}"
        texts.append(text); labels.append(1)
    for _ in range(n_samples - half):
        text = f"I am {rng.choice(_NEG_PHRASES)} with {rng.choice(_PRODUCTS)}. {rng.choice(_NEG_TAILS)}"
        texts.append(text); labels.append(0)
    combined = list(zip(texts, labels))
    rng.shuffle(combined)
    texts, labels = zip(*combined)
    return list(texts), list(labels), ["negative", "positive"]


_SPAM_POOL = [
    "Congratulations! You have been selected to receive a $1000 gift card. Click here now!",
    "URGENT: Your account has been compromised. Verify your details immediately to avoid suspension.",
    "Make $5000 a week working from home. No experience required. Apply today!",
    "You are our lucky winner! Claim your free iPhone by clicking the link below.",
    "Your bank account requires immediate verification. Log in now to avoid charges.",
    "Exclusive offer: Lose 30 pounds in 30 days with this miracle supplement. Order now!",
    "You have won a free holiday. To claim your prize call this number immediately.",
    "FINAL NOTICE: Your subscription will be charged $399 unless you cancel now.",
    "Earn unlimited passive income with this secret investment strategy revealed today.",
    "Free trial ended. Your card will be charged $89.99. Click here to cancel.",
    "Act now! Limited time offer expires tonight. Buy one get one free sale!",
    "Your PayPal account has been limited. Log in immediately to restore full access.",
    "Congratulations on being pre-approved for a $50000 personal loan. No credit check!",
    "Your parcel could not be delivered. Pay $2.99 to reschedule your delivery now.",
    "You have unclaimed funds waiting. Contact us immediately to receive your money.",
    "Double your investment in 48 hours guaranteed or your money back no questions.",
    "Your Amazon account has been suspended due to suspicious activity. Verify now.",
    "Hot singles in your area are waiting to meet you. Join completely free today.",
    "Winner selected! Reply with your address to receive your complimentary prize.",
    "Special discount for valued customers. Enter code SAVE50 to get half price off.",
]
_HAM_POOL = [
    "Hi team, please find attached the agenda for tomorrow project review meeting.",
    "The quarterly report is ready for your review in the shared drive folder.",
    "Could you let me know your availability for a call next Tuesday or Wednesday?",
    "I have reviewed your proposal and have a few questions about the timeline.",
    "The deployment was successful and all services are running normally now.",
    "Please submit your expense reports by the end of the month for processing.",
    "We have scheduled the client presentation for Thursday at two in the afternoon.",
    "The pull request has been reviewed and approved. You can merge when ready.",
    "Could you resend the invoice? I cannot locate it in my inbox from last week.",
    "The conference registration deadline has been extended until the fifteenth.",
    "Thanks for your feedback on the draft. I have incorporated all your suggestions.",
    "The server maintenance window is scheduled for Saturday night from midnight.",
    "Please review the updated documentation before the training session on Friday.",
    "Your leave request for the 24th to 28th has been approved by HR department.",
    "The budget for Q3 has been finalized and approved by the finance committee.",
    "We need to reschedule the standup as the meeting room has been double-booked.",
    "The new onboarding materials have been uploaded to the company knowledge base.",
    "Could you share the latest version of the design mockups with the whole team?",
    "The API integration is complete and has been tested in the staging environment.",
    "Please remember to update your timesheets before the Friday payroll cutoff.",
]


def _generate_spam(n_samples, seed):
    rng = random.Random(seed)
    texts, labels = [], []
    half = n_samples // 2
    for _ in range(half):
        base = rng.choice(_SPAM_POOL)
        if rng.random() < 0.3:
            base = base + " " + rng.choice(_SPAM_POOL)[:50]
        texts.append(base); labels.append(1)
    for _ in range(n_samples - half):
        base = rng.choice(_HAM_POOL)
        if rng.random() < 0.3:
            base = base + " " + rng.choice(_HAM_POOL)[:50]
        texts.append(base); labels.append(0)
    combined = list(zip(texts, labels))
    rng.shuffle(combined)
    texts, labels = zip(*combined)
    return list(texts), list(labels), ["legitimate", "spam"]


def load_tech_news(n_samples: int = 1000, seed: int = 42):
    """Tech news 4-class topic dataset (AI / Cybersecurity / Space / Medicine)."""
    return _generate_tech_news(min(n_samples, 4000), seed)


def load_sentiment(n_samples: int = 1000, seed: int = 42):
    """Binary product review sentiment dataset (positive / negative)."""
    return _generate_sentiment(min(n_samples, 3000), seed)


def load_spam(n_samples: int = 1000, seed: int = 42):
    """Binary email spam detection dataset (spam / legitimate)."""
    return _generate_spam(min(n_samples, 3000), seed)


DATASETS = {
    "Tech News (4 topics: AI, Cyber, Space, Medicine)": load_tech_news,
    "Product Reviews (positive / negative sentiment)": load_sentiment,
    "Email Spam Detection (spam / legitimate)": load_spam,
}
