
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Employee Promotion Prediction",
    page_icon="📈",
    layout="centered"
)

@st.cache_resource
def load_package():
    return joblib.load("promotion_model_package.pkl")

package = load_package()

model = package["model"]
scaler = package["scaler"]
feature_names = package["feature_names"]
input_columns = package["input_columns"]
cat_cols = package["cat_cols"]
num_cols = package["num_cols"]
numeric_medians = package["numeric_medians"]
categorical_modes = package["categorical_modes"]
categorical_options = package["categorical_options"]
numeric_ranges = package["numeric_ranges"]
best_model_name = package["best_model_name"]

st.title("Employee Promotion Prediction")
st.write(
    "Cette application prédit si un employé a une forte probabilité d'être promu "
    "à partir de ses caractéristiques RH."
)

st.sidebar.header("Informations de l'employé")

user_input = {}

for col in input_columns:
    if col in cat_cols:
        options = categorical_options.get(col, [])
        default_value = categorical_modes.get(col, options[0] if options else "")
        default_index = options.index(default_value) if default_value in options else 0

        user_input[col] = st.sidebar.selectbox(
            label=col,
            options=options,
            index=default_index
        )

    elif col in num_cols:
        info = numeric_ranges.get(col, {"min": 0.0, "max": 100.0, "median": 0.0})
        min_value = float(info["min"])
        max_value = float(info["max"])
        default_value = float(info["median"])

        # Pour les variables entières, on utilise number_input avec step=1
        if float(default_value).is_integer() and float(min_value).is_integer() and float(max_value).is_integer():
            user_input[col] = st.sidebar.number_input(
                label=col,
                min_value=int(min_value),
                max_value=int(max_value),
                value=int(default_value),
                step=1
            )
        else:
            user_input[col] = st.sidebar.number_input(
                label=col,
                min_value=min_value,
                max_value=max_value,
                value=default_value
            )

st.subheader("Données saisies")
input_df = pd.DataFrame([user_input])
st.dataframe(input_df)

def preprocess_input(df):
    df = df.copy()

    # Nettoyage des variables catégorielles
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna(categorical_modes.get(col, "unknown"))
            df[col] = df[col].astype(str).str.strip().str.lower()

    # Imputation simple des variables numériques
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(numeric_medians.get(col, 0))

    # One-Hot Encoding identique au notebook
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Réalignement strict avec les colonnes utilisées pendant l'entraînement
    df_encoded = df_encoded.reindex(columns=feature_names, fill_value=0)

    # Standardisation avec le scaler entraîné
    df_scaled = scaler.transform(df_encoded)

    return df_scaled

if st.button("Prédire la promotion"):
    X_new = preprocess_input(input_df)

    prediction = model.predict(X_new)[0]

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(X_new)[0][1]
    else:
        probability = None

    st.subheader("Résultat de la prédiction")

    if prediction == 1:
        st.success("Résultat : employé susceptible d'être promu.")
    else:
        st.warning("Résultat : employé probablement non promu.")

    if probability is not None:
        st.metric("Probabilité de promotion", f"{probability * 100:.2f}%")

        if probability >= 0.70:
            st.info("Interprétation : le profil présente une forte probabilité de promotion.")
        elif probability >= 0.40:
            st.info("Interprétation : le profil est intermédiaire. Une analyse RH complémentaire est recommandée.")
        else:
            st.info("Interprétation : le profil présente une faible probabilité de promotion selon le modèle.")

    st.caption(f"Modèle utilisé : {best_model_name}")
    st.caption(
        "Important : cette application est un outil d'aide à la décision. "
        "Elle ne doit pas remplacer l'analyse humaine du service RH."
    )
