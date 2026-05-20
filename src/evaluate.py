import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import (
    f1_score, recall_score, precision_score, roc_auc_score,
    accuracy_score, confusion_matrix, classification_report,
    roc_curve, average_precision_score, precision_recall_curve
)
from sklearn.inspection import permutation_importance

MODELS_PATH  = os.path.join(os.path.dirname(__file__), '..', 'models')
REPORTS_PATH = os.path.join(os.path.dirname(__file__), '..', 'reports')
os.makedirs(REPORTS_PATH, exist_ok=True)


def evaluate_models(trained_models, X_test, y_test):
    """Calcule les métriques sur le test set pour chaque modèle."""
    results = {}
    for name, model in trained_models.items():
        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            'Accuracy':  round(accuracy_score(y_test, y_pred), 4),
            'F1':        round(f1_score(y_test, y_pred, zero_division=0), 4),
            'Recall':    round(recall_score(y_test, y_pred, zero_division=0), 4),
            'Precision': round(precision_score(y_test, y_pred, zero_division=0), 4),
            'ROC-AUC':   round(roc_auc_score(y_test, y_proba), 4),
        }

    df = pd.DataFrame(results).T
    print("\nRésultats test set :\n", df)
    df.to_csv(os.path.join(MODELS_PATH, 'test_metrics.csv'))
    return df


def plot_confusion_matrices(trained_models, X_test, y_test):
    """Matrice de confusion pour chaque modèle."""
    n = len(trained_models)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for i, (name, model) in enumerate(trained_models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['No Churn', 'Churn'],
                    yticklabels=['No Churn', 'Churn'])
        axes[i].set_title(name)
        axes[i].set_xlabel('Prediction')
        axes[i].set_ylabel('Réel')

        tn, fp, fn, tp = cm.ravel()
        axes[i].set_xlabel(f'Prediction  (FN={fn} churners manqués)')

    for j in range(i+1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Matrices de Confusion', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_PATH, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Matrices de confusion sauvegardées")


def plot_roc_curves(trained_models, X_test, y_test):
    """Courbes ROC et Precision-Recall pour comparer les modèles."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    colors = ['blue', 'green', 'orange', 'red', 'purple', 'brown']

    for (name, model), color in zip(trained_models.items(), colors):
        y_proba = model.predict_proba(X_test)[:, 1]

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc = roc_auc_score(y_test, y_proba)
        ax1.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={auc:.3f})')

        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        ap = average_precision_score(y_test, y_proba)
        ax2.plot(rec, prec, color=color, lw=2, label=f'{name} (AP={ap:.3f})')

    ax1.plot([0, 1], [0, 1], 'k--', label='Aléatoire')
    ax1.set_xlabel('Taux Faux Positifs')
    ax1.set_ylabel('Recall')
    ax1.set_title('Courbes ROC')
    ax1.legend(fontsize=8)

    ax2.set_xlabel('Recall')
    ax2.set_ylabel('Precision')
    ax2.set_title('Courbes Precision-Recall\n(plus adapté aux données déséquilibrées)')
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_PATH, 'roc_pr_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Courbes ROC sauvegardées")


def plot_metrics_comparison(test_metrics):
    """Barplot comparatif des métriques."""
    cols = [c for c in ['F1', 'Recall', 'Precision', 'ROC-AUC'] if c in test_metrics.columns]
    ax = test_metrics[cols].plot(kind='bar', figsize=(12, 5), width=0.7)
    ax.set_title('Comparaison des performances — Test Set')
    ax.set_ylabel('Score')
    ax.set_ylim(0, 1.05)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_PATH, 'metrics_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print("Comparaison métriques sauvegardée")


def plot_feature_importance(trained_models, X_test, y_test, feature_names, top_n=15):
    """Feature importance pour les modèles basés sur des arbres."""
    tree_models = {k: v for k, v in trained_models.items()
                   if hasattr(v, 'feature_importances_')}

    for name, model in tree_models.items():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        safe_name = name.lower().replace(' ', '_')

        # Feature importance native
        imp = model.feature_importances_
        idx = np.argsort(imp)[-top_n:]
        ax1.barh([feature_names[i] for i in idx], imp[idx], color='steelblue')
        ax1.set_title(f'Feature Importance — {name}')
        ax1.set_xlabel('Importance')

        # Permutation importance (plus fiable car agnostique au modèle)
        print(f"Calcul Permutation Importance : {name}...")
        perm = permutation_importance(model, X_test, y_test,
                                      n_repeats=10, random_state=42,
                                      scoring='f1', n_jobs=-1)
        perm_idx = np.argsort(perm.importances_mean)[-top_n:]
        ax2.barh([feature_names[i] for i in perm_idx],
                 perm.importances_mean[perm_idx], color='seagreen',
                 xerr=perm.importances_std[perm_idx])
        ax2.set_title(f'Permutation Importance — {name}')
        ax2.set_xlabel('Réduction F1')

        plt.tight_layout()
        plt.savefig(os.path.join(REPORTS_PATH, f'feature_importance_{safe_name}.png'),
                    dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Feature importance sauvegardée : {name}")


def compute_shap(model, X_train, X_test, feature_names, model_name):
    print(f"\nCalcul SHAP pour : {model_name} ...")

    try:
        X_sample = X_test[:200]

        # Version spéciale modèles arbres : Random Forest / XGBoost
        if "Random Forest" in model_name or "XGBoost" in model_name:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample, check_additivity=False)

            # Cas classification binaire : SHAP renvoie une liste [classe 0, classe 1]
            if isinstance(shap_values, list):
                shap_values = shap_values[1]

            # Cas sortie 3D : on garde la classe churn = 1
            if len(shap_values.shape) == 3:
                shap_values = shap_values[:, :, 1]

            shap.summary_plot(
                shap_values,
                X_sample,
                feature_names=feature_names,
                max_display=15,
                show=False
            )

        else:
            # Version générique pour les autres modèles
            explainer = shap.Explainer(model, X_train[:500])
            shap_values = explainer(X_sample)

            if len(shap_values.values.shape) == 3:
                values = shap_values.values[:, :, 1]
                base_values = shap_values.base_values[:, 1]
            else:
                values = shap_values.values
                base_values = shap_values.base_values

            explanation = shap.Explanation(
                values=values,
                base_values=base_values,
                data=X_sample,
                feature_names=feature_names
            )

            shap.plots.beeswarm(explanation, max_display=15, show=False)

        plt.tight_layout()
        plt.savefig("reports/shap_beeswarm.png", dpi=300, bbox_inches="tight")
        plt.close()

        print("SHAP beeswarm sauvegardé")

    except Exception as e:
        print("Erreur SHAP ignorée :", e)
        print("Le reste des rapports est déjà généré.")


def analyze_errors(best_model, X_test, y_test):
    """Analyse des erreurs : focus sur les faux négatifs (churners manqués)."""
    y_pred  = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    fn = ((y_test.values == 1) & (y_pred == 0)).sum()
    fp = ((y_test.values == 0) & (y_pred == 1)).sum()

    print(f"\nFaux Negatifs (churners manques) : {fn}")
    print(f"Faux Positifs (fausses alarmes)  : {fp}")
    print(f"Ratio FN/FP : {fn/max(fp,1):.2f}")

    report = classification_report(y_test, y_pred, target_names=['No Churn', 'Churn'])
    print("\nClassification Report :\n", report)

    with open(os.path.join(REPORTS_PATH, 'classification_report.txt'), 'w') as f:
        f.write(report)


def main():
    from train import main as train_main

    trained_models, X_test, y_test, feature_names = train_main()

    with open(os.path.join(MODELS_PATH, 'best_model_name.json')) as f:
        info = json.load(f)
    best_name  = info['best_model']
    best_model = trained_models[best_name]

    test_metrics = evaluate_models(trained_models, X_test, y_test)
    plot_confusion_matrices(trained_models, X_test, y_test)
    plot_roc_curves(trained_models, X_test, y_test)
    plot_metrics_comparison(test_metrics)

    from preprocessing import prepare_data
    X_train, _, _, _, _, feature_names, df = prepare_data()

    plot_feature_importance(trained_models, X_test, y_test, feature_names)
    compute_shap(best_model, X_train, X_test, feature_names, best_name)
    analyze_errors(best_model, X_test, y_test)

    print(f"\nEvaluation complete. Graphiques dans : {REPORTS_PATH}")


if __name__ == '__main__':
    main()
