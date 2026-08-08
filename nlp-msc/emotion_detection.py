# -*- coding: utf-8 -*-
"""
================================================================================
 SUJET 10 — ANALYSE DES ÉMOTIONS DANS LES TEXTES
 Master 2 IA & Data Science — Université de Kinshasa
 Cours : Natural Language Processing (NLP)
 Titulaire : Prof. Jordan F. Masakuna | Assistant : Gradi Kamingu Lubwele
================================================================================

OBJECTIF
--------
Construire un système capable d'identifier automatiquement plusieurs
catégories d'émotions (sadness, joy, love, anger, fear, surprise) dans des
phrases en anglais, puis évaluer et comparer les performances de plusieurs
approches :

    (A) Approche classique      : TF-IDF + Régression Logistique
    (B) Approche classique bis  : TF-IDF + SVM linéaire
    (C) Approche neuronale      : Fine-tuning d'un Transformer pré-entraîné
                                   (DistilBERT) — comparaison "classique vs
                                   Transformer" demandée par les consignes.

DATASET
-------
"Emotions dataset for NLP" (Praveen Govindaraj, Kaggle)
    https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp
Il s'agit du jeu de données également utilisé dans le notebook Kaggle de
référence : "Emotion Detection in Sentences with BERT".

Structure attendue après téléchargement (voir instructions dans le README
du dossier livré, section "Reproductibilité") :

    data/train.txt
    data/val.txt
    data/test.txt

Chaque ligne est au format :  <phrase en anglais>;<label>
Exemple : "i didnt feel humiliated;sadness"

6 classes : sadness, joy, love, anger, fear, surprise
Taille    : ~16 000 phrases (train) / ~2 000 (val) / ~2 000 (test)

DÉPENDANCES (voir requirements.txt fourni séparément)
-------------------------------------------------------
    pandas, numpy, matplotlib, seaborn, scikit-learn, nltk,
    torch, transformers, datasets, evaluate, wordcloud (optionnelle)

Pour reproduire :
    pip install -r requirements.txt
    python -m nltk.downloader stopwords wordnet omw-1.4 punkt
    python emotion_detection.py
================================================================================
"""

# %% [1] IMPORTS ---------------------------------------------------------------
import os
import re
import string
import random
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from sklearn.utils import resample

warnings.filterwarnings("ignore")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# %% [2] CHARGEMENT DES DONNÉES -------------------------------------------------
DATA_DIR = "data"


def load_split(filename):
    """Charge un fichier train/val/test.txt au format 'texte;label'."""
    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path, sep=";", header=None, names=["text", "emotion"],
                      engine="python", quoting=3)
    df = df.dropna().reset_index(drop=True)
    return df


try:
    train_df = load_split("train.txt")
    val_df = load_split("val.txt")
    test_df = load_split("test.txt")
except FileNotFoundError:
    raise FileNotFoundError(
        "Fichiers introuvables. Téléchargez le dataset Kaggle "
        "'praveengovi/emotions-dataset-for-nlp' et placez train.txt, "
        "val.txt, test.txt dans le dossier ./data/ (voir README)."
    )

print("Tailles des splits :", len(train_df), len(val_df), len(test_df))
print(train_df.head())

# %% [3] ANALYSE EXPLORATOIRE (EDA) --------------------------------------------

# 3.1 Distribution des classes (train)
plt.figure(figsize=(7, 4))
order = train_df["emotion"].value_counts().index
sns.countplot(data=train_df, x="emotion", order=order, palette="viridis")
plt.title("Distribution des classes d'émotions (ensemble d'entraînement)")
plt.xlabel("Émotion")
plt.ylabel("Nombre de phrases")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/distribution_classes.png", dpi=150)
plt.close()

# 3.2 Longueur des phrases (en nombre de mots) par émotion
train_df["nb_mots"] = train_df["text"].apply(lambda t: len(t.split()))
plt.figure(figsize=(8, 4))
sns.boxplot(data=train_df, x="emotion", y="nb_mots", order=order)
plt.title("Longueur des phrases (en mots) par catégorie d'émotion")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/longueur_phrases.png", dpi=150)
plt.close()

class_counts = train_df["emotion"].value_counts()
print("\nDistribution des classes (train) :\n", class_counts)
print("\nDéséquilibre (classe majoritaire / minoritaire) : "
      f"{class_counts.max() / class_counts.min():.2f}")

# %% [4] PRÉTRAITEMENT -----------------------------------------------------------
"""
Justification des choix de prétraitement :
- Les textes proviennent de Twitter : mise en minuscules pour réduire la
  dispersion lexicale (ex. "Happy" / "happy").
- Suppression de la ponctuation et des chiffres : peu informatifs pour la
  tâche de classification d'émotion sur ce corpus.
- Suppression des stopwords : réduit le bruit pour les représentations
  TF-IDF / bag-of-words (n'est PAS appliquée pour l'entrée du Transformer,
  qui exploite le contexte complet — voir section 4.3).
- Lemmatisation : regroupe les variantes morphologiques ("feeling",
  "felt" -> "feel") afin de réduire la taille du vocabulaire pour les
  modèles classiques.
- L'impact de ces choix est étudié spécifiquement au sujet 12 du même
  cours ; ici nous justifions seulement le pipeline retenu et signalons
  en section "Limites" qu'une étude d'ablation complète n'a pas été menée
  faute de temps.
"""

import nltk  # noqa: E402
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("punkt", quiet=True)

from nltk.corpus import stopwords  # noqa: E402
from nltk.stem import WordNetLemmatizer  # noqa: E402

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text_classic(text):
    """Pipeline de prétraitement pour les modèles classiques (TF-IDF)."""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = text.split()
    tokens = [w for w in tokens if w not in STOPWORDS and len(w) > 1]
    tokens = [LEMMATIZER.lemmatize(w) for w in tokens]
    return " ".join(tokens)


def clean_text_transformer(text):
    """Nettoyage minimal pour le Transformer (on conserve le contexte)."""
    text = text.strip()
    text = re.sub(r"http\S+|www\S+", " ", text)
    return text


for df in (train_df, val_df, test_df):
    df["text_clean"] = df["text"].apply(clean_text_classic)
    df["text_bert"] = df["text"].apply(clean_text_transformer)

print("\nExemple de nettoyage :")
print(" Brut     :", train_df["text"].iloc[0])
print(" Nettoyé  :", train_df["text_clean"].iloc[0])

# %% [5] ENCODAGE DES LABELS -----------------------------------------------------
LABELS = sorted(train_df["emotion"].unique())
label2id = {lab: i for i, lab in enumerate(LABELS)}
id2label = {i: lab for lab, i in label2id.items()}

for df in (train_df, val_df, test_df):
    df["label_id"] = df["emotion"].map(label2id)

print("\nMapping des labels :", label2id)

# %% [6] REPRÉSENTATION — TF-IDF --------------------------------------------------
tfidf = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), min_df=2)
X_train_tfidf = tfidf.fit_transform(train_df["text_clean"])
X_val_tfidf = tfidf.transform(val_df["text_clean"])
X_test_tfidf = tfidf.transform(test_df["text_clean"])

y_train = train_df["label_id"].values
y_val = val_df["label_id"].values
y_test = test_df["label_id"].values

print(f"\nDimension de la matrice TF-IDF (train) : {X_train_tfidf.shape}")

# %% [7] MODÈLE A — RÉGRESSION LOGISTIQUE (TF-IDF) --------------------------------
clf_logreg = LogisticRegression(
    max_iter=1000, class_weight="balanced", C=5.0, random_state=SEED
)
clf_logreg.fit(X_train_tfidf, y_train)
pred_logreg = clf_logreg.predict(X_test_tfidf)

# %% [8] MODÈLE B — SVM LINÉAIRE (TF-IDF) ------------------------------------------
clf_svm = LinearSVC(class_weight="balanced", C=1.0, random_state=SEED)
clf_svm.fit(X_train_tfidf, y_train)
pred_svm = clf_svm.predict(X_test_tfidf)

# %% [9] MODÈLE C — TRANSFORMER PRÉ-ENTRAÎNÉ (DistilBERT fine-tuné) ---------------
"""
NB. Cette section nécessite un GPU pour un temps d'entraînement raisonnable
(quelques minutes sur GPU, ~1h+ sur CPU pour 16 000 exemples). Le code est
fourni intégralement et fonctionne aussi sur CPU (plus lentement).
Mettre RUN_TRANSFORMER = False pour ne lancer que les modèles classiques.
"""
RUN_TRANSFORMER = True

if RUN_TRANSFORMER:
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer, AutoModelForSequenceClassification,
        TrainingArguments, Trainer
    )
    import evaluate

    MODEL_NAME = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    class EmotionDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_len=64):
            self.encodings = tokenizer(
                list(texts), truncation=True, padding=True, max_length=max_len
            )
            self.labels = list(labels)

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, idx):
            item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
            item["labels"] = torch.tensor(self.labels[idx])
            return item

    train_ds = EmotionDataset(train_df["text_bert"], train_df["label_id"], tokenizer)
    val_ds = EmotionDataset(val_df["text_bert"], val_df["label_id"], tokenizer)
    test_ds = EmotionDataset(test_df["text_bert"], test_df["label_id"], tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(LABELS), id2label=id2label, label2id=label2id
    )

    accuracy_metric = evaluate.load("accuracy")
    f1_metric = evaluate.load("f1")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        acc = accuracy_metric.compute(predictions=preds, references=labels)
        f1 = f1_metric.compute(predictions=preds, references=labels, average="macro")
        return {"accuracy": acc["accuracy"], "f1_macro": f1["f1"]}

    training_args = TrainingArguments(
        output_dir="./bert_emotion_ckpt",
        num_train_epochs=3,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        logging_steps=50,
        seed=SEED,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    bert_test_output = trainer.predict(test_ds)
    pred_bert = np.argmax(bert_test_output.predictions, axis=-1)

# %% [10] ÉVALUATION -------------------------------------------------------------

def evaluate_model(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    print(f"\n=== {model_name} ===")
    print(f"Accuracy       : {acc:.4f}")
    print(f"Precision(macro): {precision:.4f}")
    print(f"Recall(macro)   : {recall:.4f}")
    print(f"F1-score(macro) : {f1:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABELS, zero_division=0))
    return {"model": model_name, "accuracy": acc, "precision": precision,
            "recall": recall, "f1": f1}


results = []
results.append(evaluate_model(y_test, pred_logreg, "TF-IDF + Régression Logistique"))
results.append(evaluate_model(y_test, pred_svm, "TF-IDF + SVM linéaire"))
if RUN_TRANSFORMER:
    results.append(evaluate_model(y_test, pred_bert, "DistilBERT fine-tuné"))

results_df = pd.DataFrame(results)
results_df.to_csv("results_summary.csv", index=False)
print("\nTableau récapitulatif :\n", results_df)

# %% [11] MATRICE DE CONFUSION (meilleur modèle) ----------------------------------
best_row = results_df.sort_values("f1", ascending=False).iloc[0]
best_pred = {"TF-IDF + Régression Logistique": pred_logreg,
             "TF-IDF + SVM linéaire": pred_svm}
if RUN_TRANSFORMER:
    best_pred["DistilBERT fine-tuné"] = pred_bert
y_best = best_pred[best_row["model"]]

cm = confusion_matrix(y_test, y_best)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABELS, yticklabels=LABELS)
plt.xlabel("Prédiction")
plt.ylabel("Vraie classe")
plt.title(f"Matrice de confusion — {best_row['model']}")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/matrice_confusion.png", dpi=150)
plt.close()

# %% [12] COMPARAISON DES MODÈLES (BAR CHART) -------------------------------------
plt.figure(figsize=(7, 4))
sns.barplot(data=results_df.melt(id_vars="model",
                                  value_vars=["accuracy", "precision", "recall", "f1"]),
            x="model", y="value", hue="variable")
plt.xticks(rotation=15)
plt.ylim(0, 1)
plt.title("Comparaison des approches sur l'ensemble de test")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/comparaison_modeles.png", dpi=150)
plt.close()

# %% [13] ANALYSE DES ERREURS -----------------------------------------------------
test_df["pred"] = [id2label[i] for i in y_best]
errors = test_df[test_df["emotion"] != test_df["pred"]]
print(f"\nNombre d'erreurs ({best_row['model']}) : {len(errors)} / {len(test_df)}")
print("\nExemples d'erreurs :")
print(errors[["text", "emotion", "pred"]].sample(min(10, len(errors)), random_state=SEED))

# Confusions les plus fréquentes
confusion_pairs = Counter(zip(errors["emotion"], errors["pred"]))
print("\nConfusions les plus fréquentes (vraie -> prédite) :")
for (true_lab, pred_lab), count in confusion_pairs.most_common(5):
    print(f"  {true_lab} -> {pred_lab} : {count} cas")

print("\n=== FIN DU PIPELINE — voir ./figures et results_summary.csv ===")
