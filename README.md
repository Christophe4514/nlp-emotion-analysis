# nlp-emotion-analysis

Master 2 IA & Data Science — Université de Kinshasa — Cours NLP (2026)  
Sujet 10 : Analyse des émotions dans les textes

## Rapport

Rapport Overleaf : [https://www.overleaf.com/read/nngbpczxqhbb#598c7a](https://www.overleaf.com/read/nngbpczxqhbb#598c7a)

Le code et les livrables sont dans le dossier [`nlp-msc/`](nlp-msc/).

## Objectif

Classifier des phrases selon 6 émotions (`anger`, `fear`, `joy`, `love`, `sadness`, `surprise`) à partir du dataset [Emotions dataset for NLP](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) (Kaggle).

## Modèles comparés

| Modèle | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|--------|----------|-------------------|----------------|------------|
| TF-IDF + Régression Logistique | 0.8965 | 0.8441 | 0.8865 | 0.8614 |
| TF-IDF + SVM linéaire | 0.9025 | 0.8509 | 0.8786 | 0.8630 |
| DistilBERT fine-tuné | **0.9310** | **0.9071** | 0.8813 | **0.8923** |

Meilleur modèle : **DistilBERT fine-tuné** (accuracy 93,10 %, 138 erreurs / 2000).

## Détail par classe (DistilBERT)

| Émotion | Precision | Recall | F1 | Support |
|---------|-----------|--------|-----|---------|
| anger | 0.92 | 0.92 | 0.92 | 275 |
| fear | 0.88 | 0.94 | 0.91 | 224 |
| joy | 0.94 | 0.95 | 0.95 | 695 |
| love | 0.85 | 0.79 | 0.82 | 159 |
| sadness | 0.97 | 0.97 | 0.97 | 581 |
| surprise | 0.89 | 0.71 | 0.79 | 66 |

## Confusions les plus fréquentes (DistilBERT)

| Vraie → Prédite | Cas |
|-----------------|-----|
| love → joy | 33 |
| joy → love | 22 |
| surprise → fear | 15 |
| sadness → anger | 11 |
| anger → sadness | 9 |

## Structure du projet

```
nlp-emotion-analysis/
├── README.md
├── nlp-msc/
│   ├── emotion_detection.py   # pipeline complet
│   ├── requirements.txt
│   ├── results_summary.csv
│   ├── figures/               # EDA, matrices de confusion, comparaison
│   ├── data/                  # train.txt, val.txt, test.txt
│   ├── rapport_sujet10_emotions.tex / .pdf
│   └── README.md              # instructions d'installation et d'exécution
└── LICENSE
```

## Démarrage rapide

```bash
cd nlp-msc
python -m venv venv
venv\Scripts\activate          # Linux/macOS : source venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4 punkt
python emotion_detection.py
```

Voir [`nlp-msc/README.md`](nlp-msc/README.md) pour le détail (dataset, reproductibilité, compilation LaTeX).
