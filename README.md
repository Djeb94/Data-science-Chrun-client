# Churn Intelligence Platform
## Projet 2 — Système Intelligent Multi-Modèles pour la Rétention Client
### EFREI M1 Data Engineering & IA — 2025/26

---

## Structure du projet

```
projet_churn/
├── data/
│   └── customer_churn.csv          ← Dataset Kaggle (à télécharger)
├── notebooks/
│   └── EDA_churn.ipynb             ← Analyse exploratoire complète
├── src/
│   ├── preprocessing.py            ← Pipeline de préparation des données
│   ├── train.py                    ← Entraînement des 4 modèles
│   └── evaluate.py                 ← Évaluation, SHAP, visualisations
├── models/                         ← Modèles sauvegardés (.pkl / .keras)
├── reports/                        ← Graphiques et rapports générés
├── dashboard/
│   └── app.py                      ← Dashboard Streamlit (4 pages)
├── api/
│   └── main.py                     ← API REST FastAPI (optionnel)
├── requirements.txt
└── README.md
```

---

## Installation

```bash
# Créer un environnement virtuel
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows

# Installer les dépendances
pip install -r requirements.txt
```

---

## Lancement (ordre recommandé)

### 1. Télécharger le dataset
Télécharger `customer_churn.csv` depuis :
https://www.kaggle.com/datasets/miadul/customer-churn-prediction-business-dataset

Placer le fichier dans `data/customer_churn.csv`

### 2. Analyse exploratoire
```bash
jupyter notebook notebooks/EDA_churn.ipynb
```

### 3. Entraînement des modèles
```bash
python src/train.py
```

### 4. Évaluation complète + SHAP
```bash
python src/evaluate.py
```

### 5. Dashboard
```bash
streamlit run dashboard/app.py
```

### 6. API REST (optionnel)
```bash
uvicorn api.main:app --reload --port 8000
# Documentation : http://localhost:8000/docs
```

---

## Modèles implémentés

| Modèle | Rôle | Type |
|--------|------|------|
| Régression Logistique | Baseline interprétable | ML Classique |
| Random Forest | Capture non-linéarités | ML Classique |
| XGBoost | Performance prédictive | ML Avancé |
| MLP (Keras) | Deep Learning | DL |

---

## Métriques utilisées

- **F1-Score** : compromis precision/recall (métrique principale)
- **Recall** : prioritaire (churner non détecté = coût élevé)
- **ROC-AUC** : discrimination globale
- **PR-AUC** : pertinent pour données déséquilibrées
- **Accuracy** : indicatif seulement (déséquilibre)

---

## API — Exemple de requête

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "gender": "Female",
    "tenure": 6,
    "contract_type": "Month-to-Month",
    "monthly_charges": 85.0,
    "total_revenue": 510.0,
    "payment_failures": 3,
    "login_frequency": 5,
    "session_duration": 15.0,
    "support_tickets": 7,
    "nps_score": -2.0
  }'
```

Réponse attendue :
```json
{
  "churn_probability": 0.8432,
  "churn_prediction": 1,
  "risk_level": "high",
  "revenue_at_risk": 862.87,
  "model_used": "XGBoost (Tuned)",
  "recommendations": [
    "Contacter le client : plusieurs échecs de paiement détectés",
    "Programme satisfaction : NPS négatif",
    "Proposer un contrat annuel avec remise"
  ]
}
```

---

## Livrables

- [x] Code source structuré (modules séparés)
- [x] Notebook EDA documenté
- [x] 4 modèles ML/DL comparés (CV + test set)
- [x] Métriques adaptées au déséquilibre de classes
- [x] Feature Importance + SHAP
- [x] Dashboard Streamlit (4 pages)
- [x] API REST FastAPI avec doc Swagger
- [ ] Rapport analytique (à rédiger)
- [ ] Support de présentation (à préparer)

---

## Auteurs
*Binôme — EFREI M1 DE&IA 2025/26*
