import numpy as np
import pandas as pd
import difflib
import itertools
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


movies = pd.read_csv("movies.csv")
movies['genres'] = movies['genres'].fillna('')


vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(movies['genres'])
cosine_sim = cosine_similarity(tfidf_matrix)

#öneri fonksiyonu
def recommend_movies(movie_name, top_n=10):
    titles = movies['title'].tolist()
    close_match = difflib.get_close_matches(movie_name, titles)

    if not close_match:
        print("Film bulunamadı!")
        return

    idx = movies[movies.title == close_match[0]].index[0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("\nMovies suggested for you:\n")
    c = 1
    for i, score in scores:
        title = movies.iloc[i]['title']
        if title != close_match[0] and c <= top_n:
            print(c, ".", title)
            c += 1


pairs = list(itertools.combinations(range(len(movies)), 2))

X, y = [], []
THRESHOLD = 0.25

for i, j in pairs[:15000]:
    sim = cosine_sim[i][j]
    X.append([sim])
    y.append(1 if sim >= THRESHOLD else 0)

X = np.array(X)
y = np.array(y)

#eğitim-test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)


# modeller

models = {
    "Logistic Regression": LogisticRegression(),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {
    "Model": [],
    "Accuracy": [],
    "Precision": [],
    "Recall": [],
    "F1-Score": []
}


for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # metrikler
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results["Model"].append(name)
    results["Accuracy"].append(acc)
    results["Precision"].append(prec)
    results["Recall"].append(rec)
    results["F1-Score"].append(f1)

    # confusion matris
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {name}")
    plt.colorbar()
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")

    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.show()


results_df = pd.DataFrame(results)
print("\nMODEL PERFORMANS KARŞILAŞTIRMASI\n")
print(results_df)

#grafikler
metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]

for metric in metrics:
    plt.figure()
    plt.bar(results_df["Model"], results_df[metric])
    plt.title(f"{metric} Comparison")
    plt.ylabel(metric)
    plt.xticks(rotation=20)
    plt.show()

#Girilen filme göre yeni film öner
movie_name = input("\nEnter your favourite movie name: ")
recommend_movies(movie_name)
