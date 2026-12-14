import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif


def select_features(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str],
    k: int = 6,
    seed: int = 42,
):
    method = method.lower()
    k = min(k, X_train.shape[1])

    if method == "rfi":
        rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
        rf.fit(X_train, y_train)
        idx = np.argsort(rf.feature_importances_)[::-1][:k]
        return X_train[:, idx], X_test[:, idx], [feature_names[i] for i in idx]

    elif method == "mi":
        scores = mutual_info_classif(X_train, y_train, random_state=seed)
        idx = np.argsort(scores)[::-1][:k]
        return X_train[:, idx], X_test[:, idx], [feature_names[i] for i in idx]

    elif method == "rfe":
        estimator = RandomForestClassifier(n_estimators=50, random_state=seed, n_jobs=-1)
        selector = RFE(estimator=estimator, n_features_to_select=k, step=1)
        X_tr = selector.fit_transform(X_train, y_train)
        X_te = selector.transform(X_test)
        selected = [feature_names[i] for i, keep in enumerate(selector.support_) if keep]
        return X_tr, X_te, selected

    elif method == "pca":
        pca = PCA(n_components=k, random_state=seed)
        X_tr = pca.fit_transform(X_train)
        X_te = pca.transform(X_test)
        comp_names = [f"PC{i+1}" for i in range(k)]
        return X_tr, X_te, comp_names

    else:
        raise ValueError(f"Unknown feature selection method: {method}")
