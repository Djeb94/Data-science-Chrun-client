import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import joblib
import os

DATA_PATH   = os.path.join(os.path.dirname(__file__), '..', 'data', 'customer_churn_business_dataset.csv')
MODELS_PATH = os.path.join(os.path.dirname(__file__), '..', 'models')


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df.columns = df.columns.str.lower().str.strip()
    print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def clean_data(df):
    df = df.copy()
    cols_to_drop = ['customer_id', 'city', 'country']
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    df = df.drop_duplicates()
    df['churn'] = df['churn'].astype(int)
    if 'complaint_type' in df.columns:
        df['complaint_type'] = df['complaint_type'].fillna('Unknown')
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())
    print(f"Après nettoyage : {df.shape[0]} lignes, {df.shape[1]} colonnes")
    return df


def feature_engineering(df):
    df = df.copy()
    if 'support_tickets' in df.columns and 'tenure_months' in df.columns:
        df['tickets_per_month'] = df['support_tickets'] / (df['tenure_months'] + 1)
    if 'total_revenue' in df.columns:
        df['total_revenue_log'] = np.log1p(df['total_revenue'])
    return df


def prepare_data(path=DATA_PATH, test_size=0.2, random_state=42):
    df = load_data(path)
    df = clean_data(df)
    df = feature_engineering(df)

    X = df.drop(columns=['churn'])
    y = df['churn']

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(f"Features numériques ({len(num_cols)}) : {num_cols}")
    print(f"Features catégorielles ({len(cat_cols)}) : {cat_cols}")

    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    cat_encoded = ohe.fit_transform(X[cat_cols])
    cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
    cat_df = pd.DataFrame(cat_encoded, columns=cat_feature_names, index=X.index)

    X_full = pd.concat([X[num_cols], cat_df], axis=1)
    feature_names = list(X_full.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_full, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Train : {len(X_train)} | Test : {len(X_test)}")
    print(f"Taux churn train={y_train.mean():.3f} | test={y_test.mean():.3f}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    os.makedirs(MODELS_PATH, exist_ok=True)
    joblib.dump(scaler,        os.path.join(MODELS_PATH, 'scaler.pkl'))
    joblib.dump(ohe,           os.path.join(MODELS_PATH, 'ohe.pkl'))
    joblib.dump(feature_names, os.path.join(MODELS_PATH, 'feature_names.pkl'))
    joblib.dump({'num_cols': num_cols, 'cat_cols': cat_cols},
                os.path.join(MODELS_PATH, 'col_order.pkl'))

    print(f"Preprocessing terminé. Shape X_train : {X_train_scaled.shape}")
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names, df


if __name__ == '__main__':
    prepare_data()
