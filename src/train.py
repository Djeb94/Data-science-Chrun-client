import numpy as np
import pandas as pd
import joblib
import os
import json
import warnings
import time
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.metrics import f1_score, recall_score, precision_score, roc_auc_score, accuracy_score
from xgboost import XGBClassifier
from imblearn.under_sampling import RandomUnderSampler

from preprocessing import prepare_data

MODELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models')
os.makedirs(MODELS_PATH, exist_ok=True)


def main():

    # Données
    X_train, X_test, y_train, y_test, scaler, feature_names, df = prepare_data()


    print(f"\nTaux de churn train : {y_train.mean():.1%}")
    print("→ Déséquilibre détecté, on applique undersampling sur le train set")

    # Undersampling
    print("Distribution avant undersampling :")
    print(y_train.value_counts())
    undersampler = RandomUnderSampler(random_state=42)
    X_train_res, y_train_res = undersampler.fit_resample(X_train, y_train)
    print("\nDistribution après undersampling :")
    print(y_train_res.value_counts())

    # Définition des modèles
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),
        'XGBoost': XGBClassifier(
            n_estimators=200,
            learning_rate=0.1,
            scale_pos_weight=1,
            random_state=42,
            eval_metric='logloss',
            verbosity=0
        ),
        'MLP (Deep Learning)': MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            max_iter=200,
            early_stopping=True,
            random_state=42
        )
    }

    # Cross-Validation (5 folds)
    print("\n=== Cross-Validation (5 folds stratifiés) ===")
    cv_results = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\n{name}...")

        f1_scores  = cross_val_score(model, X_train_res, y_train_res, cv=skf, scoring='f1', n_jobs=-1)
        auc_scores = cross_val_score(model, X_train_res, y_train_res, cv=skf, scoring='roc_auc', n_jobs=-1)

        cv_results[name] = {
            'f1_mean':      f1_scores.mean(),
            'f1_std':       f1_scores.std(),
            'roc_auc_mean': auc_scores.mean(),
        }
        print(f"  F1 = {f1_scores.mean():.4f} ± {f1_scores.std():.4f}")
        print(f"  ROC-AUC = {auc_scores.mean():.4f}")

    cv_df = pd.DataFrame(cv_results).T
    print("\nRésumé CV :\n", cv_df.round(4))
    cv_df.to_csv(os.path.join(MODELS_PATH, 'cv_results.csv'))

    # Entraînement final sur tout le train set
    print("\n=== Entraînement final ===")
    trained_models = {}
    training_times = {}

    for name, model in models.items():

        print(f"\nEntraînement : {name}")

        start = time.perf_counter()

        model.fit(X_train_res, y_train_res)

        end = time.perf_counter()

        elapsed = round(end - start, 3)

        training_times[name] = elapsed

        print(f"Temps d'entraînement : {elapsed:.3f} sec")

        trained_models[name] = model

        safe_name = (
            name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )

        joblib.dump(
            model,
            os.path.join(MODELS_PATH, f"{safe_name}.pkl")
        )

    # 6. Évaluation sur le test set
    print("\n=== Évaluation sur le Train Set ===")

    train_results = {}

    for name, model in trained_models.items():

        y_pred_train = model.predict(X_train_res)

        y_proba_train = model.predict_proba(X_train_res)[:, 1]

        train_results[name] = {
            "Accuracy": round(accuracy_score(y_train_res, y_pred_train), 4),
            "F1": round(f1_score(y_train_res, y_pred_train), 4),
            "Recall": round(recall_score(y_train_res, y_pred_train), 4),
            "Precision": round(precision_score(y_train_res, y_pred_train), 4),
            "ROC-AUC": round(roc_auc_score(y_train_res, y_proba_train), 4),
        }

    train_df = pd.DataFrame(train_results).T

    print(train_df)

    train_df.to_csv(
        os.path.join(MODELS_PATH, "train_metrics.csv")
    )

    print("\n=== Évaluation sur le Test Set ===")
    test_results = {}
    for name, model in trained_models.items():
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        test_results[name] = {
            'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'F1':        round(f1_score(y_test, y_pred), 4),
            'Recall':    round(recall_score(y_test, y_pred), 4),
            'Precision': round(precision_score(y_test, y_pred), 4),
            'ROC-AUC':   round(roc_auc_score(y_test, y_proba), 4),
        }

    test_df = pd.DataFrame(test_results).T
    print(test_df)
    test_df.to_csv(os.path.join(MODELS_PATH, 'test_metrics.csv'))

    training_df = pd.DataFrame.from_dict(
    training_times,
    orient="index",
    columns=["Training_Time_sec"]
    )

    training_df.to_csv(
        os.path.join(MODELS_PATH, "training_times.csv")
    )

    print("\nTemps d'entraînement")

    print(training_df)

    print("\n==============================")
    print("Comparaison Train / Test")
    print("==============================")

    comparison_df = pd.DataFrame({
        "Recall_Train": train_df["Recall"],
        "Recall_Test": test_df["Recall"],
        "F1_Train": train_df["F1"],
        "F1_Test": test_df["F1"]
    })

    print(comparison_df.round(4))

    comparison_df.to_csv(
        os.path.join(MODELS_PATH, "train_test_comparison.csv")
    )

    # Sélection du meilleur modèle
    best_name = test_df['Recall'].idxmax()
    print(f"\nMeilleur modèle selon le Recall : {best_name}")
    print(f"  Recall = {test_df.loc[best_name, 'Recall']}")
    print(f"  F1     = {test_df.loc[best_name, 'F1']}")
    print(f"  AUC    = {test_df.loc[best_name, 'ROC-AUC']}")

    # Optimisation du meilleur modèle (GridSearch)
    print(f"\n=== GridSearch sur Random Forest ===")
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth':    [5, 10, None],
        'min_samples_split': [2, 5],
    }
    gs = GridSearchCV(
        RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1),
        param_grid,
        cv=3,
        scoring='f1',
        n_jobs=-1
    )
    gs.fit(X_train_res, y_train_res)
    print(f"Meilleurs params : {gs.best_params_}")
    print(f"Meilleur F1 CV : {gs.best_score_:.4f}")

    trained_models['Random Forest (Tuned)'] = gs.best_estimator_
    joblib.dump(gs.best_estimator_, os.path.join(MODELS_PATH, 'random_forest_tuned.pkl'))

    with open(os.path.join(MODELS_PATH, 'best_model_name.json'), 'w') as f:
        json.dump({
            'best_model':    best_name,
            'feature_names': feature_names,
        }, f, indent=2)

    print(f"\nTerminé ! Modèles sauvegardés dans {MODELS_PATH}/")
    return trained_models, X_test, y_test, feature_names


if __name__ == '__main__':
    main()
