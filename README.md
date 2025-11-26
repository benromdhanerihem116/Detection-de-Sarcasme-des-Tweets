# Détection de Sarcasme des Tweets: Pipeline de Classification de Texte 

## Objectif du Projet et Proposition de Valeur (Project Objective & Value Proposition)

Ce mini-projet présente une **chaîne complète de Machine Learning (ML) en bout en bout** appliquée au domaine du **Traitement Automatique du Langage Naturel (NLP)**. L'objectif principal est de concevoir, développer et évaluer un classifieur capable de distinguer avec précision les tweets **sarcastiques** des tweets **non sarcastiques**.

Ce dépôt démontre une maîtrise des compétences clés suivantes :

* **Prétraitement de Données Textuelles**: Maîtrise des techniques de nettoyage de texte, de la **Lemmatisation**, et de la suppression des mots vides (**Stop Word Removal**).
* **Ingénierie des Caractéristiques pour le NLP** (**Feature Engineering pour le NLP**): Utilisation de la méthode de **Vectorisation TF-IDF (Term Frequency-Inverse Document Frequency)** pour transformer le texte brut en données numériques.
* **Modélisation Classique de ML**: Comparaison rigoureuse et sélection de l'algorithme optimal parmi **SVM** (Machine à Vecteurs de Support), Régression Logistique, Naïve Bayes, et autres modèles de Gradient Boosting.
* **Évaluation**: Utilisation d'un **jeu de test séparé et dédié** pour garantir que les métriques de performance finales sont fiables et représentatives de la généralisation en conditions réelles.

---

## Résultats Clés et Métriques de Performance (Key Results & Performance Metrics)

Le modèle final sélectionné est le **SVM (Support Vector Machine)**, choisi pour sa performance robuste et son efficacité supérieure à opérer une séparation claire sur les caractéristiques TF-IDF.

| Étape d'Évaluation (Evaluation Stage) | Modèle Final (Final Model) | Métrique Clé (Key Metric) | Résultat (Result) |
| :--- | :---: | :---: | :--- |
| Jeu de Test Final (Données Inédites) | SVM | Précision (Accuracy) | **60%** |
| Comparaison (Classe Sarcastique) | SVM | Score F1 (F1-Score) | **0.28%** |
| Comparaison (Classe Non Sarcastique) | SVM | Score F1 (F1-Score) | **0.71%** |

### Analyse Critique de la Performance (Critical Performance Analysis - Demonstrating Analytical Depth)

L'analyse de la **Matrice de Confusion** sur le jeu de test final a révélé une observation critique : le modèle a détecté 112 tweets sarcastiques parmi 200 tweets sarcastiques (impliquant **88 Faux Négatifs**), **mais il a encore des difficultés à différencier clairement les tweets non sarcastiques qui contiennent des mots positifs (ce qui peut entraîner des Faux Positifs)**.  Cette évaluation approfondie est essentielle pour orienter le travail futur vers l'amélioration du **Rappel (Recall)** de la classe minoritaire.

---

## Méthodologie et Pile Technique (Methodology and Technical Stack)

### 1. Traitement et Préparation des Données (Data Processing and Preparation)
* **Taille du Jeu de Données (Dataset Size)**: Le projet a utilisé 3468 tweets pour l'entraînement/validation qui est biaisé (75% tweets non sarcastiques et 25% tweets sarcastiques) et un jeu de test séparé de 1400 tweets (`task_A_En_test.csv`) pour la validation finale.
* **Prétraitement**: Tous les tweets ont été nettoyés (suppression des liens, mentions, caractères spéciaux) et soumis à la **Lemmatisation** et à la suppression des *Stop Words* en anglais.

### 2. Ingénierie des Caractéristiques (Feature Engineering)
* **Algorithme**: **TF-IDF Vectorizer** (Term Frequency-Inverse Document Frequency).
* **Impact**: Le TF-IDF a généré avec succès des caractéristiques descriptives en pondérant l'importance des mots, donnant un poids plus élevé aux termes rares qui sont souvent déterminants dans l'expression du sarcasme.

### 3. Comparaison des Modèles (Model Comparison)
Huit algorithmes de classification distincts ont été entraînés, comparés et optimisés via **GridSearchCV** (Recherche par grille) pour garantir une sélection optimale :
* **SVM (Support Vector Machine)(Sélectionné)**
* Régression Logistique
* Naïve Bayes (MultinomialNB, ComplementNB)
* k-Nearest Neighbors (kNN)
* Forêt Aléatoire (Random Forest)
* Gradient Boosting (XGBoost, LightGBM)

### Pile Technique (Technical Stack)

| Catégorie (Category) | Outils & Librairies (Tools & Libraries) |
| :--- | :--- |
| **Langage** | Python 3.11.9 |
| **NLP/Prétraitement** | `nltk` (Lemmatisation, Stop Words) |
| **Ingénierie des Caractéristiques** | `sklearn.feature_extraction.text` (TfidfVectorizer) |
| **Machine Learning** | `sklearn` (Classifieurs, Métriques, `GridSearchCV`) |
| **Boosting** | `xgboost`, `lightgbm` |
| **Données/Visualisation** | `numpy`, `pandas`, `matplotlib`, `seaborn` |

---

## Instructions d'Exécution (Execution Instructions)

Le pipeline complet du projet est entièrement reproductible en suivant ces étapes :

1. **Cloner le Dépôt (Clone the Repository):** (Télécharger les fichiers du projet)
    ```bash
    git clone [https://github.com/benromdhanerihem116/Detection-de-Sarcasme-des-Tweets.git](https://github.com/benromdhanerihem116/Detection-de-Sarcasme-des-Tweets.git)
    cd Detection-de-Sarcasme-des-Tweets
    ```

2. **Installer les Dépendances Requises (Install Required Dependencies):** (Installer les outils Python nécessaires)
    ```bash
    pip install numpy pandas re wordcloud matplotlib seaborn scikit-learn nltk xgboost lightgbm jupyter
    ```

3. **Configuration des Données (Data Setup - Crucial!):**
    Le notebook utilise deux jeux de données distincts. Assurez-vous que les fichiers de données d'entraînement et de test, **`train.En.csv`** et **`task_A_En_test.csv`**, sont placés à la racine de votre projet, comme ceci :
    ```
    .
    ├── MiniProjetML.ipynb
    ├── README.md
    ├── train.En.csv        <-- DONNÉES D'ENTRAÎNEMENT 
    └── task_A_En_test.csv  <-- DONNÉES DE TEST FINAL 
    ```

4. **Lancer l'Analyse (Run the Analysis):** (Ouvrir et exécuter le Notebook)
    ```bash
    jupyter notebook MiniProjetML.ipynb
    ```
    ⚠️ **NOTE IMPORTANTE SUR L'EXÉCUTION (IMPORTANT NOTE ON EXECUTION):**
    Le notebook utilise la bibliothèque `nltk` pour la Lemmatisation et les Stop Words. Si ce n'est pas déjà fait, vous pourriez avoir besoin d'exécuter la commande suivante (ou la cellule d'importation dans le notebook) avant de lancer le prétraitement :
    ```bash
    python -c "import nltk; nltk.download(['punkt', 'stopwords', 'wordnet'])"
    ```
    Suivez les cellules restantes pour le chargement des données, la vectorisation TF-IDF, l'entraînement des modèles, et l'évaluation finale.

---

## Travaux Futurs et Prochaines Étapes (Future Work & Next Steps - Demonstrating Proactivity)

Pour dépasser la performance actuelle, les prochaines étapes logiques impliquent la transition vers des techniques d'Apprentissage Profond (Deep Learning) :

1. **Transfer Learning (Transformers)**: Implémenter un modèle Transformer pré-entraîné (ex. **BERT, RoBERTa**) pour extraire des *Embeddings* contextuels sophistiqués capables de mieux saisir l'ironie et les inversions sémantiques.
2. **Architectures Récurrentes (LSTM)**: Utiliser des réseaux **LSTM** (Long Short-Term Memory) pour modéliser la séquence des mots, car le sarcasme dépend souvent de la dépendance et de l'ordre des mots dans une phrase.
3. **Augmentation des Données (Data Augmentation)**: Techniques d'augmentation du jeu de données textuelles (ex. remplacement de synonymes) pour accroître la taille de l'ensemble d'entraînement et améliorer la capacité de généralisation.

---
## Contact
**Rihem Ben Romdhane**

* **E-mail :** <benromdhanerihem7@gmail.com> 
* **LinkedIn :** [Mon Profil LinkedIn](https://www.linkedin.com/in/rihem-ben-romdhane/)