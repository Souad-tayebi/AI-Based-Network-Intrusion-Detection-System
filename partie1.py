import os
import glob
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 1000)


def main():
    # =========================================================================
    # 1. VERIFICATION DES 8 FICHIERS CSV ET INTEGRATION (TP6)
    # =========================================================================
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_DIR = os.path.join(BASE_DIR, "prepared_data")

    excluded_files = {"train_no_pca.csv", "test_no_pca.csv", "train_pca.csv", "test_pca.csv"}
    csv_files = sorted(
        f for f in glob.glob(os.path.join(BASE_DIR, "*.csv"))
        if os.path.basename(f) not in excluded_files
    )

    if len(csv_files) == 0:
        raise FileNotFoundError(f"Aucun fichier CSV trouvé dans : {BASE_DIR}")

    print("=" * 80)
    print(f"1. VERIFICATION ET INTEGRATION DES FICHIERS CSV ({len(csv_files)} fichiers)")
    print("=" * 80)

    dataframes_list = []
    reference_columns = None
    coherence_report = []

    for file_path in csv_files:
        df_part = pd.read_csv(file_path, encoding="latin1", low_memory=False)
        df_part.columns = df_part.columns.str.strip()
        df_part = df_part.dropna(how="all")  # Supprimer les lignes totalement vides

        if reference_columns is None:
            reference_columns = list(df_part.columns)

        coherence_report.append({
            "Fichier": os.path.basename(file_path),
            "Lignes": df_part.shape[0],
            "Colonnes": df_part.shape[1],
            "Structure_Coherente": (list(df_part.columns) == reference_columns)
        })
        dataframes_list.append(df_part)

    print(pd.DataFrame(coherence_report).to_string(index=False))

    # Garder uniquement les colonnes communes si un fichier diffère légèrement
    common_cols = list(dataframes_list[0].columns)
    for df_part in dataframes_list[1:]:
        part_set = set(df_part.columns)
        common_cols = [c for c in common_cols if c in part_set]

    if len(common_cols) != len(reference_columns):
        print(f"\nAttention : colonnes harmonisées sur l'intersection commune ({len(common_cols)} colonnes).")
        dataframes_list = [df_part[common_cols] for df_part in dataframes_list]

    dataframe = pd.concat(dataframes_list, axis=0, ignore_index=True)
    del dataframes_list

    # Supprimer les lignes sans Label avant de nettoyer la colonne Label
    dataframe = dataframe.dropna(subset=["Label"]).reset_index(drop=True)
    dataframe["Label"] = (
        dataframe["Label"]
        .astype(str)
        .str.strip()
        # Symboles illisibles (ex: "Web Attack ï¿½ XSS") remplacés par "-"
        .str.replace(r"[^\x00-\x7F]+", "-", regex=True)
        .str.replace(r"\s+", " ", regex=True)
    )

    # Identifier les colonnes non numériques (ex: Flow ID, Source IP, Destination IP, Timestamp)
    non_numeric_useless_cols = []
    for col in list(dataframe.columns):
        if col == "Label":
            continue
        if dataframe[col].dtype == "object":
            non_null = dataframe[col].dropna()
            if len(non_null) == 0:
                non_numeric_useless_cols.append(col)
            else:
                converted = pd.to_numeric(non_null, errors="coerce")
                valid_ratio = converted.notna().mean()
                if valid_ratio < 0.5:
                    # Colonne texte / identifiant / timestamp -> variable inutile
                    non_numeric_useless_cols.append(col)
                else:
                    # Colonne numérique contenant quelques chaînes comme 'Infinity' ou 'NaN'
                    dataframe[col] = pd.to_numeric(dataframe[col], errors="coerce")

    if len(non_numeric_useless_cols) > 0:
        print(f"\nColonnes identifiants/texte inutiles supprimées ({len(non_numeric_useless_cols)}) : {non_numeric_useless_cols}")
        dataframe = dataframe.drop(columns=non_numeric_useless_cols)

    print("\nDataset shape :", dataframe.shape)
    print("Nombre d'observations :", dataframe.shape[0])
    print("Nombre de features    :", dataframe.shape[1] - 1)

    # =========================================================================
    # 2. ANALYSE EXPLORATOIRE STATISTIQUE (TP5_1, TP1, TP3)
    # =========================================================================
    print("\n" + "=" * 80)
    print("2. ANALYSE EXPLORATOIRE STATISTIQUE")
    print("=" * 80)

    print("\n--- Informations du dataset ---")
    dataframe.info()

    # Distribution des classes (colonne Label)
    class_distribution = pd.DataFrame({
        "Effectif": dataframe["Label"].value_counts(),
        "Pourcentage (%)": (dataframe["Label"].value_counts(normalize=True) * 100).round(4)
    })
    print("\n--- Distribution des classes (Label) ---")
    print(class_distribution)

    # Résumé statistique (comme dans TP5_1)
    numerical_features = dataframe.drop(columns=["Label"])
    num_no_inf = numerical_features.replace([np.inf, -np.inf], np.nan)

    statistical_summary = pd.DataFrame(index=num_no_inf.columns)
    statistical_summary["Count"] = num_no_inf.count()
    statistical_summary["Mean"] = num_no_inf.mean()
    statistical_summary["Median"] = num_no_inf.median()
    statistical_summary["Std"] = num_no_inf.std()
    statistical_summary["Variance"] = num_no_inf.var()
    statistical_summary["Min"] = num_no_inf.min()
    statistical_summary["Q1"] = num_no_inf.quantile(0.25)
    statistical_summary["Q3"] = num_no_inf.quantile(0.75)
    statistical_summary["Max"] = num_no_inf.max()
    statistical_summary["Range"] = statistical_summary["Max"] - statistical_summary["Min"]
    statistical_summary["IQR"] = statistical_summary["Q3"] - statistical_summary["Q1"]
    statistical_summary["Skewness"] = num_no_inf.skew()

    print("\n--- Résumé statistique des features ---")
    print(statistical_summary.round(4))

    # =========================================================================
    # 3. AUDIT ET TRAITEMENT DE LA QUALITE DES DONNEES (TP5_1 & TP5_2)
    # =========================================================================
    print("\n" + "=" * 80)
    print("3. AUDIT ET TRAITEMENT DE LA QUALITE DES DONNEES")
    print("=" * 80)

    nan_counts = numerical_features.isnull().sum()
    inf_counts = np.isinf(numerical_features).sum()
    zero_counts = numerical_features.eq(0).sum()
    neg_counts = numerical_features.lt(0).sum()

    Q1 = num_no_inf.quantile(0.25)
    Q3 = num_no_inf.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outlier_counts = ((num_no_inf < lower_bound) | (num_no_inf > upper_bound)).sum()
    del num_no_inf, numerical_features

    quality_report = pd.DataFrame({
        "Data Type": dataframe.drop(columns=["Label"]).dtypes.astype(str),
        "Missing (NaN)": nan_counts,
        "Infinite (±inf)": inf_counts,
        "Zero Values": zero_counts,
        "Negative Values": neg_counts,
        "Unique Values": dataframe.drop(columns=["Label"]).nunique(),
        "Outliers (IQR)": outlier_counts,
        "Outliers (%)": (outlier_counts / len(dataframe) * 100).round(2)
    })
    print("\n--- Rapport de qualité des données (avant nettoyage) ---")
    print(quality_report)

    dup_count = dataframe.duplicated().sum()
    print(f"\nDoublons détectés : {dup_count} ({dup_count / len(dataframe) * 100:.2f} %)")

    unique_counts = dataframe.nunique(dropna=False)
    constant_cols = unique_counts[unique_counts <= 1].index.tolist()
    print(f"Colonnes constantes ({len(constant_cols)}) : {constant_cols}")

    dup_name_cols = [c for c in dataframe.columns if c.endswith(".1")]
    print(f"Colonnes redondantes par nom (.1) : {dup_name_cols}")

    # --- Nettoyage ---
    before_rows, before_cols = dataframe.shape

    # a) Supprimer les colonnes dupliquées (ex: Fwd Header Length.1)
    for col in dup_name_cols:
        base_col = col[:-2]
        if base_col in dataframe.columns and dataframe[col].equals(dataframe[base_col]):
            dataframe = dataframe.drop(columns=[col])
            print(f"Colonne dupliquée supprimée : {col}")

    # b) Supprimer les colonnes strictement constantes
    if len(constant_cols) > 0:
        dataframe = dataframe.drop(columns=constant_cols)

    # c) Remplacer ±inf par NaN
    num_cols = dataframe.select_dtypes(include=[np.number]).columns
    dataframe[num_cols] = dataframe[num_cols].replace([np.inf, -np.inf], np.nan)

    # Supprimer les colonnes contenant > 50% de NaN (si existantes) avant de supprimer les lignes NaN
    high_nan_cols = dataframe.columns[dataframe.isnull().mean() > 0.5].tolist()
    if len(high_nan_cols) > 0:
        print(f"Colonnes supprimées (> 50% NaN) : {high_nan_cols}")
        dataframe = dataframe.drop(columns=high_nan_cols)

    nan_inf_rows = int(dataframe.isnull().any(axis=1).sum())
    dataframe = dataframe.dropna(axis=0, how="any")

    # d) Supprimer les valeurs invalides (Flow Duration < 0)
    invalid_dur = 0
    if "Flow Duration" in dataframe.columns:
        invalid_dur = int((dataframe["Flow Duration"] < 0).sum())
        if invalid_dur > 0:
            dataframe = dataframe[dataframe["Flow Duration"] >= 0]

    # e) Supprimer les doublons exacts avant le split (évite la fuite Train/Test)
    dup_removed = int(dataframe.duplicated().sum())
    dataframe = dataframe.drop_duplicates(keep="first").reset_index(drop=True)

    if len(dataframe) == 0:
        raise ValueError("Le dataset est vide après nettoyage ! Vérifie le contenu des fichiers CSV.")

    # Optimisation mémoire (float64 -> float32, int64 -> int32)
    f_cols = dataframe.select_dtypes(include=["float64"]).columns
    i_cols = dataframe.select_dtypes(include=["int64"]).columns
    dataframe[f_cols] = dataframe[f_cols].astype("float32")
    dataframe[i_cols] = dataframe[i_cols].astype("int32")

    print("\n--- Résumé du nettoyage ---")
    print(f"Dimensions avant nettoyage : {(before_rows, before_cols)}")
    print(f"Lignes supprimées (NaN/Inf) : {nan_inf_rows}")
    print(f"Lignes supprimées (Flow Duration < 0) : {invalid_dur}")
    print(f"Doublons exacts supprimés : {dup_removed}")
    print(f"Dimensions après nettoyage : {dataframe.shape}")

    print("\n--- Distribution des classes après nettoyage ---")
    print(pd.DataFrame({
        "Effectif": dataframe["Label"].value_counts(),
        "Pourcentage (%)": (dataframe["Label"].value_counts(normalize=True) * 100).round(4)
    }))

    # =========================================================================
    # 4. DIVISION TRAIN (80%) / TEST (20%) STRATIFIEE (TP1 - TP4 & TP6)
    # =========================================================================
    print("\n" + "=" * 80)
    print("4. DIVISION TRAIN (80%) / TEST (20%) STRATIFIEE")
    print("=" * 80)

    X = dataframe.drop(columns=["Label"])
    Y = dataframe["Label"]

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.20, random_state=42, stratify=Y
    )
    del dataframe, X, Y

    print("X_train shape :", X_train.shape)
    print("X_test shape  :", X_test.shape)

    # Optionnel : Réduction stratifiée du volume sur X_train uniquement (TP6)
    APPLY_SUBSAMPLING = False
    SUBSAMPLE_FRAC = 0.5

    if APPLY_SUBSAMPLING:
        train_tmp = X_train.copy()
        train_tmp["Label"] = Y_train.values

        sampled_parts = []
        for _, grp in train_tmp.groupby("Label"):
            if len(grp) <= 500:
                sampled_parts.append(grp)
            else:
                sampled_parts.append(grp.sample(frac=SUBSAMPLE_FRAC, random_state=42))

        train_sampled = pd.concat(sampled_parts, axis=0).sample(frac=1.0, random_state=42)
        Y_train = train_sampled["Label"]
        X_train = train_sampled.drop(columns=["Label"])
        del train_tmp, train_sampled
        print("X_train après sous-échantillonnage stratifié :", X_train.shape)

    # =========================================================================
    # 5. TRANSFORMATION, SELECTION & STANDARDISATION (FIT SUR X_train) (TP5_2 & TP6)
    # =========================================================================
    print("\n" + "=" * 80)
    print("5. PRETRAITEMENTS (FIT SUR X_train UNIQUEMENT -> ZERO DATA LEAKAGE)")
    print("=" * 80)

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Quasi-constantes (TP5_2 : valeur dominante >= 95 %), calculées sur X_train uniquement
    dominant_frequency = X_train.apply(lambda col: col.value_counts(normalize=True).max())
    near_constant_cols = dominant_frequency[dominant_frequency >= 0.95].index.tolist()
    X_train = X_train.drop(columns=near_constant_cols)
    X_test = X_test.drop(columns=near_constant_cols)
    print(f"Features quasi-constantes supprimées : {len(near_constant_cols)} -> {near_constant_cols}")

    # a) Log transformation sur features >= 0 et asymétriques (TP5_2)
    skew_train = X_train.skew()
    min_train = X_train.min()
    log_cols = [col for col in X_train.columns if min_train[col] >= 0 and skew_train[col] > 1.0]

    X_train[log_cols] = np.log1p(X_train[log_cols])
    X_test[log_cols] = np.log1p(X_test[log_cols].clip(lower=0))
    print(f"Features transformées par np.log1p : {len(log_cols)}")

    # b) VarianceThreshold sur X_train uniquement (TP6)
    var_selector = VarianceThreshold(threshold=1e-5)
    var_selector.fit(X_train)
    kept_var_cols = X_train.columns[var_selector.get_support()].tolist()
    dropped_var_cols = [c for c in X_train.columns if c not in kept_var_cols]

    X_train = X_train[kept_var_cols]
    X_test = X_test[kept_var_cols]
    print(f"Features supprimées par VarianceThreshold (1e-5) : {len(dropped_var_cols)} -> {dropped_var_cols}")

    # c) Sélection par corrélation sur X_train uniquement (méthode du TP6, seuil relevé de 0.9 à 0.95)
    corr_matrix = X_train.corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    corr_threshold = 0.95
    to_drop_corr = [col for col in upper_triangle.columns if any(upper_triangle[col] > corr_threshold)]

    X_train = X_train.drop(columns=to_drop_corr)
    X_test = X_test.drop(columns=to_drop_corr)
    selected_features = X_train.columns.tolist()

    print(f"Features redondantes supprimées (corr > {corr_threshold}) : {len(to_drop_corr)}")
    print(f"Features conservées (Version SANS PCA) : {len(selected_features)}")

    # d) Standardisation (TP5_2 & TP6 : fit sur X_train uniquement)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype("float32")
    X_test_scaled = scaler.transform(X_test).astype("float32")
    del X_train, X_test

    # Reconstruction des DataFrames Version 1 (sans PCA)
    train_no_pca_df = pd.DataFrame(X_train_scaled, columns=selected_features)
    train_no_pca_df["Label"] = Y_train.values

    test_no_pca_df = pd.DataFrame(X_test_scaled, columns=selected_features)
    test_no_pca_df["Label"] = Y_test.values

    print("Version 1 (SANS PCA) - Train :", train_no_pca_df.shape, "| Test :", test_no_pca_df.shape)

    # =========================================================================
    # 6. REDUCTION DIMENSIONNELLE AVEC PCA (TP6)
    # =========================================================================
    print("\n" + "=" * 80)
    print("6. REDUCTION DIMENSIONNELLE AVEC PCA (FIT SUR X_train_scaled)")
    print("=" * 80)

    pca_full = PCA()
    pca_full.fit(X_train_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)

    pca_summary = pd.DataFrame({
        "Composante": [f"PC{i+1}" for i in range(len(cum_var))],
        "Variance Expliquée (%)": (pca_full.explained_variance_ratio_ * 100).round(3),
        "Variance Cumulée (%)": (cum_var * 100).round(3)
    })
    print("\n--- Variance expliquée par PCA (25 premières composantes) ---")
    print(pca_summary.head(25).to_string(index=False))

    # Version 2 : PCA conservant 95% de la variance expliquée
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled).astype("float32")
    X_test_pca = pca.transform(X_test_scaled).astype("float32")
    del X_train_scaled, X_test_scaled

    pca_cols = [f"PC{i+1}" for i in range(pca.n_components_)]

    train_pca_df = pd.DataFrame(X_train_pca, columns=pca_cols)
    train_pca_df["Label"] = Y_train.values

    test_pca_df = pd.DataFrame(X_test_pca, columns=pca_cols)
    test_pca_df["Label"] = Y_test.values

    print(f"\nComposantes retenues (>= 95% variance) : {pca.n_components_}")
    print(f"Variance totale conservée : {pca.explained_variance_ratio_.sum() * 100:.2f} %")
    print("Version 2 (AVEC PCA) - Train :", train_pca_df.shape, "| Test :", test_pca_df.shape)

    # =========================================================================
    # 7. SAUVEGARDE EN CSV POUR LES PARTIES 2 ET 3 (TP5_2 & TP6)
    # =========================================================================
    print("\n" + "=" * 80)
    print("7. SAUVEGARDE DES FICHIERS CSV (SANS PCA ET AVEC PCA)")
    print("=" * 80)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    train_no_pca_df.to_csv(os.path.join(OUTPUT_DIR, "train_no_pca.csv"), index=False)
    test_no_pca_df.to_csv(os.path.join(OUTPUT_DIR, "test_no_pca.csv"), index=False)
    train_pca_df.to_csv(os.path.join(OUTPUT_DIR, "train_pca.csv"), index=False)
    test_pca_df.to_csv(os.path.join(OUTPUT_DIR, "test_pca.csv"), index=False)

    print(f"Sauvegarde terminée dans '{OUTPUT_DIR}' :")
    print(" - train_no_pca.csv")
    print(" - test_no_pca.csv")
    print(" - train_pca.csv")
    print(" - test_pca.csv")


    # =========================================================================
    # 8. DESEQUILIBRE DES CLASSES (point 7 du projet) - calcul sur Y_train uniquement
    # =========================================================================
    print("\n" + "=" * 80)
    print("8. GESTION DU DESEQUILIBRE : POIDS DES CLASSES (Y_train UNIQUEMENT)")
    print("=" * 80)

    classes = np.unique(Y_train)
    # poids = nb_total / (nb_classes * nb_exemples_de_la_classe)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=Y_train)

    print("\n--- Poids des classes ---")
    print(pd.DataFrame({
        "Effectif (train)": Y_train.value_counts().reindex(classes).values,
        "Poids": weights.round(4)
    }, index=classes))


if __name__ == "__main__":
    main()