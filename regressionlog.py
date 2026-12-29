import os
import time
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Dossier créé par le code de la partie 1
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "prepared_data")
OUT_DIR = os.path.join(BASE_DIR, "resultats_logreg")


def main():
    results = []
    os.makedirs(OUT_DIR, exist_ok=True)

    for version, suffix in [("Sans PCA", "no_pca"), ("Avec PCA", "pca")]:
        # 1. Charger les données préparées (déjà standardisées)
        train = pd.read_csv(os.path.join(DATA_DIR, f"train_{suffix}.csv"))
        test = pd.read_csv(os.path.join(DATA_DIR, f"test_{suffix}.csv"))

        X_train = train.drop(columns=["Label"])
        X_test = test.drop(columns=["Label"])

        for task in ["Binaire", "Multiclasse"]:
            print("\n" + "=" * 80)
            print(f"LOGISTIC REGRESSION - {task.upper()} ({version})")
            print("=" * 80)

            # 2. Cible : BENIGN / ATTACK (partie 2) ou labels d'origine (partie 3)
            if task == "Binaire":
                Y_train = pd.Series(np.where(train["Label"] == "BENIGN", "BENIGN", "ATTACK"))
                Y_test = pd.Series(np.where(test["Label"] == "BENIGN", "BENIGN", "ATTACK"))
                metric_params = {"average": "binary", "pos_label": "ATTACK"}
            else:
                Y_train = train["Label"]
                Y_test = test["Label"]
                metric_params = {"average": "macro"}  # même poids pour chaque classe

            print("X_train :", X_train.shape, "| X_test :", X_test.shape)
            print("\nDistribution des classes (train) :")
            print(Y_train.value_counts())

            # 3. Entraînement (class_weight="balanced" : gestion du déséquilibre)
            model = LogisticRegression(max_iter=1000, class_weight="balanced")

            start = time.time()
            model.fit(X_train, Y_train)
            train_time = time.time() - start

            # 4. Évaluation sur le jeu de test
            start = time.time()
            Y_pred = model.predict(X_test)
            predict_time = time.time() - start
            tag = f"{task.lower()}_{suffix}"

            accuracy = accuracy_score(Y_test, Y_pred)
            precision = precision_score(Y_test, Y_pred, zero_division=0, **metric_params)
            recall = recall_score(Y_test, Y_pred, zero_division=0, **metric_params)
            f1 = f1_score(Y_test, Y_pred, zero_division=0, **metric_params)

            print("\nAccuracy ↑:", accuracy)
            print("Precision ↑:", precision)
            print("Recall ↑:", recall)
            print("F1-score ↑:", f1)

            # Résultats classe par classe (utile pour les classes minoritaires)
            if task == "Multiclasse":
                print("\nClassification report:")
                print(classification_report(Y_test, Y_pred, digits=4, zero_division=0))

            print("Classes (ordre de la matrice) :", list(model.classes_))
            print("Confusion matrix:")
            print(confusion_matrix(Y_test, Y_pred, labels=model.classes_))

            # Prédiction sur la première instance du test (comme dans TP1)
            print("\n", X_test[0:1], "\n")
            print("Prediction:", model.predict(X_test[0:1])[0])
            print("Target:", Y_test.iloc[0])

            # Sauvegarde pour l'interface
            joblib.dump(model, os.path.join(OUT_DIR, f"model_{tag}.joblib"))
            with open(os.path.join(OUT_DIR, f"report_{tag}.txt"), "w", encoding="utf-8") as f:
                f.write(classification_report(Y_test, Y_pred, digits=4, zero_division=0))
            fig, ax = plt.subplots(figsize=(6, 5) if task == "Binaire" else (12, 11))
            ConfusionMatrixDisplay.from_predictions(Y_test, Y_pred, labels=model.classes_, ax=ax,
                                                    cmap="Blues", xticks_rotation=90, colorbar=False)
            ax.set_title(f"Logistic Regression - {task} ({version})")
            fig.tight_layout()
            fig.savefig(os.path.join(OUT_DIR, f"confusion_{tag}.png"), dpi=150)
            plt.close(fig)

            results.append({
                "Problème": task,
                "Version": version,
                "Accuracy": accuracy,
                "Precision": precision,
                "Recall": recall,
                "F1-score": f1,
                "F1 pondéré": f1_score(Y_test, Y_pred, average="weighted", zero_division=0),
                "Entraînement (s)": train_time,
                "Prédiction (s)": predict_time
            })

    # 5. Comparaison (binaire : classe ATTACK ; multiclasse : moyenne macro)
    print("\n" + "=" * 80)
    print("COMPARAISON DES RESULTATS")
    print("=" * 80)
    pd.DataFrame(results).to_csv(os.path.join(OUT_DIR, "comparaison.csv"), index=False)
    print(pd.DataFrame(results).sort_values("Problème").round(4).to_string(index=False))


if __name__ == "__main__":
    main()