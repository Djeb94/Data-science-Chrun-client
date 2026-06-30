"""
Lancer : python -m streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from preprocessing import load_data, clean_data, feature_engineering

st.set_page_config(page_title="Churn Dashboard", layout="wide")

BASE_DIR    = os.path.join(os.path.dirname(__file__), '..')
MODELS_PATH = os.path.join(BASE_DIR, 'models')
REPORTS_PATH = os.path.join(BASE_DIR, 'reports')


@st.cache_data
def get_data():
    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)
    return df


@st.cache_resource
def get_models():
    models = {}
    files = {
        'Logistic Regression':   'logistic_regression.pkl',
        'Random Forest':         'random_forest.pkl',
        'Random Forest (Tuned)': 'random_forest_tuned.pkl',
        'XGBoost':               'xgboost.pkl',
        'MLP (Deep Learning)':   'mlp_(deep_learning)_.pkl',
    }
    for name, f in files.items():
        path = os.path.join(MODELS_PATH, f)
        if os.path.exists(path):
            models[name] = joblib.load(path)
    return models


@st.cache_data
def get_metrics():
    cv   = pd.read_csv(os.path.join(MODELS_PATH, 'cv_results.csv'),   index_col=0) if os.path.exists(os.path.join(MODELS_PATH, 'cv_results.csv'))   else pd.DataFrame()
    test = pd.read_csv(os.path.join(MODELS_PATH, 'test_metrics.csv'), index_col=0) if os.path.exists(os.path.join(MODELS_PATH, 'test_metrics.csv')) else pd.DataFrame()
    return cv, test


@st.cache_resource
def get_preprocessing():
    scaler        = joblib.load(os.path.join(MODELS_PATH, 'scaler.pkl'))
    ohe           = joblib.load(os.path.join(MODELS_PATH, 'ohe.pkl'))
    feature_names = joblib.load(os.path.join(MODELS_PATH, 'feature_names.pkl'))
    col_order     = joblib.load(os.path.join(MODELS_PATH, 'col_order.pkl'))
    return scaler, ohe, feature_names, col_order['num_cols'], col_order['cat_cols']


# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("", ["Vue Globale", "Exploration", "Modeles", "Simulateur"])
st.sidebar.divider()
st.sidebar.write("Dataset : 10 000 clients")
st.sidebar.write("Source : Kaggle")


# PAGE 1 : Vue Globale
if page == "Vue Globale":
    st.title("Vue Globale")

    df = get_data()
    _, test_metrics = get_metrics()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total clients", f"{len(df):,}")
    col2.metric("Taux de churn", f"{df['churn'].mean():.1%}")
    col3.metric("Clients a risque", f"{df['churn'].sum():,}")
    col4.metric("Revenu a risque", f"€{df.loc[df['churn']==1,'total_revenue'].sum():,.0f}")

    st.divider()

    col_l, col_r = st.columns(2)
    with col_l:
        counts = df['churn'].value_counts().reset_index()
        counts.columns = ['Churn', 'Count']
        counts['Churn'] = counts['Churn'].map({0: 'Fidele', 1: 'Churner'})
        fig = px.pie(counts, values='Count', names='Churn',
                     title='Répartition des clients',
                     color_discrete_map={'Fidele': '#2ecc71', 'Churner': '#e74c3c'},
                     hole=0.3)
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        churn_c = df.groupby('contract_type')['churn'].mean().reset_index()
        churn_c.columns = ['Contrat', 'Taux Churn']
        fig2 = px.bar(churn_c, x='Contrat', y='Taux Churn',
                      title='Taux de churn par type de contrat',
                      text_auto='.1%')
        st.plotly_chart(fig2, use_container_width=True)

    if not test_metrics.empty:
        st.subheader("Meilleur modele")
        best = test_metrics['Recall'].idxmax()
        c1, c2, c3 = st.columns(3)
        c1.metric("Modele", best)
        c2.metric("Recall", f"{test_metrics.loc[best,'Recall']:.3f}")
        c3.metric("F1", f"{test_metrics.loc[best,'F1']:.3f}")


# PAGE 2 : Exploration
elif page == "Exploration":
    st.title("Exploration des données")

    df = get_data()

    with st.expander("Apercu des données"):
        st.dataframe(df.head(20), use_container_width=True)

    with st.expander("Statistiques descriptives"):
        st.dataframe(df.describe().round(2), use_container_width=True)

    st.subheader("Distribution d'une variable")
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c != 'churn']
    col = st.selectbox("Choisir une variable", num_cols)

    fig = px.histogram(df, x=col,
                       color=df['churn'].map({0: 'Fidele', 1: 'Churner'}),
                       barmode='overlay', nbins=40, opacity=0.7,
                       title=f'Distribution de {col} selon le statut churn',
                       color_discrete_map={'Fidele': '#2ecc71', 'Churner': '#e74c3c'})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matrice de correlation")
    corr = df.select_dtypes(include=[np.number]).corr()
    fig2 = px.imshow(corr, text_auto='.2f', aspect='auto',
                     color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                     title='Matrice de corrélation')
    fig2.update_layout(height=600)
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Variables les plus correlees au churn")
    churn_corr = corr['churn'].drop('churn').abs().sort_values(ascending=False).head(10)
    fig3 = px.bar(x=churn_corr.index, y=churn_corr.values,
                  title='Top 10 corrélations avec le churn',
                  labels={'x': 'Variable', 'y': 'Corrélation absolue'})
    st.plotly_chart(fig3, use_container_width=True)


# PAGE 3 : Modeles
elif page == "Modeles":
    st.title("Comparaison des modeles")

    cv_metrics, test_metrics = get_metrics()

    tab1, tab2, tab3, tab4 = st.tabs([
    "Cross-Validation",
    "Test Set",
    "Graphiques",
    "Analyse RNCP"
])

    with tab1:
        if not cv_metrics.empty:
            st.subheader("Cross-Validation 5 folds (sur données SMOTE)")
            st.dataframe(cv_metrics.round(4), use_container_width=True)
            st.caption("Note : scores calculés sur données SMOTE rééquilibrées, d'où les F1 élevés.")

    with tab2:
        if not test_metrics.empty:
            st.subheader("Test Set (données réelles, 2000 clients)")
            st.dataframe(test_metrics.round(4), use_container_width=True)
            st.caption("Le modele retenu est celui avec le meilleur Recall : detecter le plus de churners.")

            best = test_metrics['Recall'].idxmax()
            st.success(f"Modele retenu : **{best}** — Recall = {test_metrics.loc[best,'Recall']:.4f}")

    with tab3:
        roc_path = os.path.abspath(os.path.join(REPORTS_PATH, 'roc_pr_curves.png'))
        if os.path.exists(roc_path):
            with open(roc_path, 'rb') as f:
                st.image(f.read(), caption="Courbes ROC et Precision-Recall", width=900)
        else:
            st.info("Lancez src/evaluate.py pour générer les courbes.")

        shap_path = os.path.abspath(os.path.join(REPORTS_PATH, 'shap_beeswarm.png'))
        if os.path.exists(shap_path):
            st.subheader("SHAP - Importance des variables")
            with open(shap_path, 'rb') as f:
                st.image(f.read(), caption="Impact de chaque variable sur la prédiction", width=900)

    with tab4:
        st.title("Analyse RNCP")
        st.subheader("Vérification du surapprentissage")

        if os.path.exists(os.path.join(MODELS_PATH, "train_test_comparison.csv")):
            comparison = pd.read_csv(
                os.path.join(MODELS_PATH, "train_test_comparison.csv"),
                index_col=0
            )

            st.dataframe(comparison.round(3), use_container_width=True)

            fig = px.bar(
                comparison.reset_index(),
                x="index",
                y=["Recall_Train", "Recall_Test"],
                barmode="group",
                title="Comparaison Train / Test"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.info(
                "Les performances du Random Forest restent proches entre le train "
                "et le test. La validation croisée confirme une bonne capacité "
                "de généralisation malgré un léger surapprentissage des modèles "
                "à base d'arbres."
            )

        st.divider()
        st.subheader("Écoresponsabilité")

        if os.path.exists(os.path.join(MODELS_PATH, "training_times.csv")):

            training = pd.read_csv(
                os.path.join(MODELS_PATH, "training_times.csv"),
                index_col=0
            )

            test = pd.read_csv(
                os.path.join(MODELS_PATH, "test_metrics.csv"),
                index_col=0
            )

            eco = training.join(test["Recall"])
            st.dataframe(eco.round(3), use_container_width=True)

            fig2 = px.scatter(
                eco.reset_index(),
                x="Training_Time_sec",
                y="Recall",
                text="index",
                title="Compromis performance / coût de calcul"
            )

            fig2.update_traces(textposition="top center")

            st.plotly_chart(fig2, use_container_width=True)

            st.success(
                "Le Random Forest présente le meilleur compromis entre "
                "performance prédictive et coût de calcul. Le MLP nécessite "
                "davantage de ressources sans amélioration significative du recall."
            )

        st.divider()

        st.subheader("Limites du modèle")

        st.metric("Clients du jeu de test", "2 000")

        st.warning(
            """
        ### Interprétation métier

        Le jeu de test contient **2 000 clients**.

        Le modèle a été optimisé pour privilégier le **Recall (~81 %)** plutôt que la précision.

        Avec une **Precision d'environ 24 %**, il génère volontairement un nombre important d'alertes afin de détecter la majorité des clients susceptibles de quitter l'entreprise.

        Dans un contexte CRM, ce compromis est assumé : contacter inutilement certains clients coûte généralement moins cher que perdre un client réellement à risque.

        Cette stratégie permet donc de maximiser les actions de rétention tout en limitant le risque de laisser partir un client à forte valeur.
            """
        )


# PAGE 4 : Simulateur
elif page == "Simulateur":
    st.title("Simulateur - Prediction en temps reel")
    st.write("Saisissez les caractéristiques d'un client pour prédire sa probabilité de churn.")

    models = get_models()
    if not models:
        st.error("Aucun modele disponible. Lancez src/train.py d'abord.")
        st.stop()

    try:
        scaler, ohe, feature_names, num_cols, cat_cols = get_preprocessing()
    except Exception as e:
        st.error(f"Erreur chargement preprocessing : {e}")
        st.stop()

    model_name = st.selectbox("Modele", list(models.keys()))
    model      = models[model_name]

    st.divider()
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Profil")
        age           = st.slider("Age", 18, 80, 35)
        gender        = st.selectbox("Genre", ['Male', 'Female'])
        tenure_months = st.slider("Anciennete (mois)", 0, 72, 12)
        contract_type = st.selectbox("Contrat", ['Monthly', 'Yearly', 'Quarterly'])

    with c2:
        st.subheader("Finance")
        monthly_fee      = st.slider("Frais mensuels (€)", 10, 200, 65)
        total_revenue    = st.slider("Revenu total (€)", 0, 10000, monthly_fee * tenure_months)
        payment_failures = st.slider("Echecs paiement", 0, 10, 1)

    with c3:
        st.subheader("Engagement")
        monthly_logins   = st.slider("Connexions/mois", 0, 50, 15)
        avg_session_time = st.slider("Duree session (min)", 0, 120, 30)
        support_tickets  = st.slider("Tickets support", 0, 20, 2)
        nps_score        = st.slider("Score NPS", -100, 100, 10)

    if st.button("Predire", type="primary", use_container_width=True):
        row = {
            'age': age, 'gender': gender, 'tenure_months': tenure_months,
            'contract_type': contract_type, 'monthly_fee': monthly_fee,
            'total_revenue': total_revenue, 'payment_failures': payment_failures,
            'monthly_logins': monthly_logins, 'avg_session_time': avg_session_time,
            'support_tickets': support_tickets, 'nps_score': nps_score,
            'customer_segment': 'Individual', 'signup_channel': 'Web',
            'payment_method': 'Card', 'weekly_active_days': 3,
            'features_used': 5, 'usage_growth_rate': 0.0, 'last_login_days_ago': 7,
            'discount_applied': 'No', 'price_increase_last_3m': 'No',
            'avg_resolution_time': 25.0, 'complaint_type': 'Unknown',
            'csat_score': 3.0, 'escalations': 0, 'email_open_rate': 0.5,
            'marketing_click_rate': 0.3, 'survey_response': 'Neutral',
            'referral_count': 1,
        }
        df_input = pd.DataFrame([row])
        df_input['tickets_per_month'] = df_input['support_tickets'] / max(tenure_months, 1)
        df_input['total_revenue_log'] = np.log1p(df_input['total_revenue'])

        try:
            cat_enc  = ohe.transform(df_input[cat_cols])
            cat_df   = pd.DataFrame(cat_enc, columns=ohe.get_feature_names_out(cat_cols))
            X_df     = pd.concat([df_input[num_cols].reset_index(drop=True), cat_df], axis=1)
            X_df     = X_df.reindex(columns=feature_names, fill_value=0)
            X        = scaler.transform(X_df.values)
            proba    = model.predict_proba(X)[0, 1]

            st.divider()
            r1, r2, r3 = st.columns([1, 1, 2])

            with r1:
                if proba >= 0.7:
                    st.error("RISQUE ELEVE")
                elif proba >= 0.4:
                    st.warning("RISQUE MODERE")
                else:
                    st.success("RISQUE FAIBLE")
                st.metric("Probabilite churn", f"{proba:.1%}")

            with r2:
                st.metric("Revenu a risque/an", f"€{monthly_fee*12*proba:,.0f}")
                st.metric("Modele", model_name)

            with r3:
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=proba * 100,
                    number={'suffix': '%'},
                    gauge={
                        'axis': {'range': [0, 100]},
                        'bar': {'color': 'red' if proba > 0.5 else 'green'},
                        'steps': [
                            {'range': [0, 40],  'color': '#d5f5e3'},
                            {'range': [40, 70], 'color': '#fef9e7'},
                            {'range': [70, 100],'color': '#fadbd8'},
                        ],
                    },
                    title={'text': "Probabilite de churn"}
                ))
                fig.update_layout(height=220, margin=dict(t=40, b=0))
                st.plotly_chart(fig, use_container_width=True)

            st.subheader("Recommandations")
            if payment_failures >= 3:
                st.write("- Contacter le client : echecs de paiement répétés")
            if nps_score < 0:
                st.write("- Programme satisfaction : NPS negatif")
            if support_tickets >= 5:
                st.write("- Escalade support : trop de tickets ouverts")
            if contract_type == 'Monthly' and proba > 0.5:
                st.write("- Proposer passage en contrat annuel avec remise")
            if monthly_logins < 5:
                st.write("- Campagne re-engagement : faible utilisation")
            if payment_failures < 3 and nps_score >= 0 and support_tickets < 5:
                st.write("- Client stable, suivi mensuel suffisant")

        except Exception as e:
            st.error(f"Erreur prediction : {e}")
