# Sujet 10 — Analyse des émotions dans les textes

Master 2 IA & Data Science — Université de Kinshasa — Cours NLP
Prof. Jordan F. Masakuna / Assistant Gradi Kamingu Lubwele

## 1. Contenu du livrable

- `emotion_detection.py` : pipeline complet (EDA, prétraitement, TF-IDF +
  Régression Logistique, TF-IDF + SVM linéaire, fine-tuning DistilBERT,
  évaluation, matrice de confusion, analyse d'erreurs).
- `requirements.txt` : dépendances Python.
- `rapport_sujet10_emotions.tex` (+ `.pdf`) : rapport au format demandé.
- `figures/` : figures générées par le script (à régénérer en exécutant
  le code — les figures livrées avec le rapport sont des espaces réservés
  à remplacer par les sorties réelles, voir section 8 du rapport).

## 2. Dataset

"Emotions dataset for NLP" (Praveen Govindaraj, Kaggle) :
https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp

1. Télécharger le dataset depuis Kaggle (compte requis) — c'est le jeu de
   données utilisé par le notebook de référence indiqué dans l'énoncé
   ("Emotion Detection in Sentences with BERT — acc 92%").
2. Créer un dossier `data/` à la racine du projet.
3. Y placer `train.txt`, `val.txt`, `test.txt` (format `phrase;emotion`).

## 3. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet omw-1.4 punkt
```

## 4. Exécution

```bash
python emotion_detection.py
```

Le script :
1. charge les 3 splits ;
2. produit les graphiques d'exploration (`figures/distribution_classes.png`,
   `figures/longueur_phrases.png`) ;
3. prétraite les textes (nettoyage, stopwords, lemmatisation) ;
4. entraîne et évalue 3 modèles (Régression Logistique, SVM linéaire,
   DistilBERT fine-tuné) ;
5. sauvegarde `results_summary.csv`, `figures/matrice_confusion.png` et
   `figures/comparaison_modeles.png` ;
6. affiche une analyse des erreurs les plus fréquentes.

Pour exécuter uniquement les modèles classiques (sans GPU, plus rapide),
mettre `RUN_TRANSFORMER = False` dans le script (section 9).

## 5. Reproductibilité

`SEED = 42` est fixé pour NumPy et PyTorch. Les résultats peuvent
néanmoins varier légèrement selon la version des librairies et le
matériel (CPU/GPU) utilisé pour l'entraînement du Transformer.

## 6. Compilation du rapport LaTeX

```bash
pdflatex rapport_sujet10_emotions.tex
pdflatex rapport_sujet10_emotions.tex   # deuxième passe pour les renvois
```

**Important** : le rapport livré contient des cadres marqués
« ESPACE RÉSERVÉ POUR FIGURE » et des tableaux de résultats signalés
« valeurs fictives » — ils doivent être remplacés par les figures du
dossier `figures/` et les chiffres réels obtenus après exécution du
script sur votre machine avant la remise finale.
