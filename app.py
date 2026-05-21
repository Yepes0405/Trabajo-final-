import streamlit as st
import joblib
import os
import pandas as pd

# --- Cargar el modelo y los escaladores/codificadores ---
save_directory = '/content/drive/MyDrive/Análisis de datos con IA/Preparación de datos creados para el trabajo final'

try:
    # Asegúrate de usar los nombres correctos de los escaladores cargados
    best_knn_model = joblib.load(os.path.join(save_directory, 'best_knn_model.joblib'))
    scaler_loan_luxury = joblib.load(os.path.join(save_directory, 'minmax_scaler_loan_luxury.joblib'))
    scaler_assets_standard = joblib.load(os.path.join(save_directory, 'standard_scaler_assets.joblib'))
    scaler_loan_cibil = joblib.load(os.path.join(save_directory, 'minmax_scaler_loan_cibil.joblib'))
    label_encoder = joblib.load(os.path.join(save_directory, 'label_encoder_loan_status.joblib'))
except Exception as e:
    st.error(f"Error al cargar el modelo o los codificadores: {e}")
    st.stop() # Detener la aplicación si no se pueden cargar los componentes

# --- Definir la función de predicción ---
def predict_loan_status(loan_amount, loan_term, cibil_score, residential_assets_value, commercial_assets_value, luxury_assets_value):
    # Aplicar los mismos escalados que se usaron durante el entrenamiento
    # MinMaxScaler para loan_amount y luxury_assets_value
    scaled_loan_luxury_values = scaler_loan_luxury.transform([[loan_amount, luxury_assets_value]])
    loan_amount_scaled = scaled_loan_luxury_values[0, 0]
    luxury_assets_value_scaled = scaled_loan_luxury_values[0, 1]

    # StandardScaler para residential_assets_value y commercial_assets_value
    scaled_assets_values = scaler_assets_standard.transform([[residential_assets_value, commercial_assets_value]])
    residential_assets_value_scaled = scaled_assets_values[0, 0]
    commercial_assets_value_scaled = scaled_assets_values[0, 1]

    # MinMaxScaler para loan_term y cibil_score
    scaled_loan_cibil_values = scaler_loan_cibil.transform([[loan_term, cibil_score]])
    loan_term_scaled = scaled_loan_cibil_values[0, 0]
    cibil_score_scaled = scaled_loan_cibil_values[0, 1]

    # Crear el array de características en el orden correcto para la predicción
    features = [
        loan_amount_scaled,
        loan_term_scaled,
        cibil_score_scaled,
        residential_assets_value_scaled,
        commercial_assets_value_scaled,
        luxury_assets_value_scaled
    ]

    # Realizar la predicción
    prediction_encoded = best_knn_model.predict([features])

    # Decodificar la predicción
    prediction = label_encoder.inverse_transform(prediction_encoded)

    return prediction[0]

# --- Construir la interfaz de usuario con Streamlit ---
st.set_page_config(page_title="Predicción de Aprobación de Crédito", layout="centered")

st.title("🏦 Aplicación de Predicción de Aprobación de Crédito")
st.write("Introduce los detalles del solicitante para predecir si su préstamo será aprobado o rechazado.")

with st.form("loan_prediction_form"):
    st.header("Datos del Solicitante")
    loan_amount = st.number_input("Monto del Préstamo (€)", min_value=100000, max_value=50000000, value=15000000, step=100000)
    loan_term = st.selectbox("Plazo del Préstamo (años)", options=[8, 12, 18, 20, 24], index=2)
    cibil_score = st.slider("Puntuación CIBIL", min_value=300, max_value=900, value=750)
    residential_assets_value = st.number_input("Valor de Activos Residenciales (€)", min_value=0, max_value=30000000, value=5000000, step=100000)
    commercial_assets_value = st.number_input("Valor de Activos Comerciales (€)", min_value=0, max_value=20000000, value=2000000, step=100000)
    luxury_assets_value = st.number_input("Valor de Activos de Lujo (€)", min_value=0, max_value=40000000, value=10000000, step=100000)

    submitted = st.form_submit_button("Predecir Aprobación")

    if submitted:
        result = predict_loan_status(
            loan_amount, loan_term, cibil_score,
            residential_assets_value, commercial_assets_value, luxury_assets_value
        )

        st.subheader("Resultado de la Predicción:")
        if result == 'Approved':
            st.success(f"✅ El préstamo será: **{result}**")
        else:
            st.error(f"❌ El préstamo será: **{result}**")
