"""Interface du projet MLDP. Lancer : streamlit run app.py"""
import os
import re
import numpy as np
import pandas as pd
import streamlit as st

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "prepared_data")
DOSSIERS = {"Logistic Regression": "resultats_logreg",
            "LightGBM": "resultats_notebook",
            "MLP": "resultats_mlp"}
FICHIERS = {"Logistic Regression": "model_{}.joblib", "LightGBM": "model_{}.txt", "MLP": "model_{}.keras"}
VERSIONS = {"Sans PCA": "no_pca", "Avec PCA": "pca"}


def chemin(modele, fichier):
    return os.path.join(BASE, DOSSIERS[modele], fichier)


@st.cache_data
def charger_test(suffix):
    df = pd.read_csv(os.path.join(DATA_DIR, f"test_{suffix}.csv"))
    X = df.drop(columns=["Label"]).to_numpy(dtype="float32")
    return X, df["Label"].to_numpy().astype(str)


@st.cache_resource
def charger_modele(modele, tag):
    path = chemin(modele, FICHIERS[modele].format(tag))
    if modele == "Logistic Regression":
        import joblib
        return joblib.load(path)
    if modele == "LightGBM":
        import lightgbm as lgb
        return lgb.Booster(model_file=path)
    from tensorflow import keras
    return keras.models.load_model(path)


def predire(modele, tag, x, classes, binaire):
    """Retourne (classe prédite, probabilités par classe)."""
    model = charger_modele(modele, tag)
    if modele == "Logistic Regression":
        x = pd.DataFrame(x, columns=model.feature_names_in_)
        proba = pd.Series(model.predict_proba(x)[0], index=model.classes_)
    else:
        if modele == "LightGBM":
            p = np.asarray(model.predict(x))
        else:
            p = model.predict(x, verbose=0)
        p = p.ravel()
        if binaire:
            proba = pd.Series([1 - p[0], p[0]], index=["BENIGN", "ATTACK"])
        else:
            proba = pd.Series(p, index=classes)
    return proba.idxmax(), proba.sort_values(ascending=False)


def lire_comparaison():
    tables = [pd.read_csv(chemin(m, "comparaison.csv")).assign(Modèle=m)
              for m in DOSSIERS if os.path.exists(chemin(m, "comparaison.csv"))]
    return pd.concat(tables, ignore_index=True) if tables else None


def lire_rapport(path):
    """Precision, recall, F1 et effectif par classe depuis un classification_report."""
    lignes = []
    with open(path, encoding="utf-8") as f:
        for ligne in f:
            m = re.match(r"^\s*(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", ligne)
            if m and not m[1].endswith("avg"):
                lignes.append({"Classe": m[1], "Precision": float(m[2]), "Recall": float(m[3]),
                               "F1": float(m[4]), "Effectif": int(m[5])})
    return pd.DataFrame(lignes)


st.set_page_config(page_title="Détection d'intrusions", page_icon="🛡️", layout="wide")
st.title("🛡️ Détection d'intrusions réseau (CIC-IDS2017)")

c1, c2 = st.columns(2)
probleme = c1.radio("Problème", ["Binaire", "Multiclasse"], horizontal=True)
version = c2.radio("Version des données", list(VERSIONS), horizontal=True)
binaire = probleme == "Binaire"
suffix = VERSIONS[version]
tag = f"{probleme.lower()}_{suffix}"

onglet_test, onglet_comp, onglet_rares = st.tabs(["Tester un flux", "Comparer les modèles", "Classes rares"])

with onglet_test:
    if not os.path.exists(os.path.join(DATA_DIR, f"test_{suffix}.csv")):
        st.warning("Fichier de test introuvable dans prepared_data/.")
    else:
        X, labels = charger_test(suffix)
        classes = np.unique(labels)
        choix = st.selectbox("Type de trafic réel", classes)
        indices = np.where(labels == choix)[0]
        numero = st.number_input(f"Exemple (1 à {len(indices)})", 1, len(indices), 1)
        x = X[indices[numero - 1]:indices[numero - 1] + 1]
        reel = ("BENIGN" if choix == "BENIGN" else "ATTACK") if binaire else choix

        if st.button("Analyser ce flux", type="primary"):
            for colonne, modele in zip(st.columns(3), DOSSIERS):
                with colonne:
                    st.subheader(modele)
                    if not os.path.exists(chemin(modele, FICHIERS[modele].format(tag))):
                        st.info("Modèle pas encore sauvegardé.")
                        continue
                    try:
                        pred, proba = predire(modele, tag, x, classes, binaire)
                    except Exception as e:
                        st.error(f"Erreur : {e}")
                        continue
                    (st.success if pred == reel else st.error)(f"Prédit : {pred}")
                    st.caption(f"Réel : {reel}")
                    st.dataframe(proba.head(3).rename("Probabilité").round(4))

with onglet_comp:
    comp = lire_comparaison()
    if comp is None:
        st.info("Aucun fichier comparaison.csv trouvé.")
    else:
        sel = comp[(comp["Problème"] == probleme) & (comp["Version"] == version)].set_index("Modèle")
        if sel.empty:
            st.info("Pas encore de résultats pour ce choix.")
        else:
            st.dataframe(sel.drop(columns=["Problème", "Version"]).round(4))
            st.subheader("Scores")
            st.bar_chart(sel[["Precision", "Recall", "F1-score"]], stack=False)
            temps = [c for c in ["Entraînement (s)", "Prédiction (s)"] if c in sel]
            for colonne, nom in zip(st.columns(2), temps):
                colonne.subheader(nom)
                colonne.bar_chart(sel[nom])
    st.subheader("Matrices de confusion")
    for colonne, modele in zip(st.columns(3), DOSSIERS):
        image = chemin(modele, f"confusion_{tag}.png")
        if os.path.exists(image):
            colonne.image(image, caption=modele)
        else:
            colonne.info(f"{modele} : pas encore disponible.")

with onglet_rares:
    rapports = {m: lire_rapport(chemin(m, f"report_{tag}.txt")).set_index("Classe")
                for m in DOSSIERS if os.path.exists(chemin(m, f"report_{tag}.txt"))}
    if not rapports:
        st.info("Aucun rapport trouvé.")
    else:
        f1 = pd.DataFrame({m: r["F1"] for m, r in rapports.items()})
        f1["Effectif test"] = next(iter(rapports.values()))["Effectif"]
        f1 = f1.sort_values("Effectif test")
        st.caption("Classes triées de la plus rare à la plus fréquente.")
        st.dataframe(f1)
        st.bar_chart(f1.drop(columns="Effectif test"), stack=False, horizontal=True)
