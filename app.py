import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Student Success Predictor", page_icon="🎓")

# Fungsi Load File
def get_file_path(filename):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(current_dir, filename)
    return path if os.path.exists(path) else None

@st.cache_resource
def load_components():
    f_model = get_file_path('model_student_status.pkl')
    f_label = get_file_path('label_encoder.pkl')
    f_feat = get_file_path('features_list.pkl')
    
    if not f_model or not f_label or not f_feat:
        return None, None, None
    
    return joblib.load(f_model), joblib.load(f_label), joblib.load(f_feat)

model, le, COLUMNS_TRAINED = load_components()

if model is None:
    st.error("Komponen model gagal dimuat. Pastikan file .pkl sudah ada di GitHub.")
    st.stop()

st.title("🎓 Student Success Prediction Prototype")
st.sidebar.header("Input Data Mahasiswa")

def get_user_input():
    # Form input sesuai dengan fitur yang dilatih di Notebook
    marital = st.sidebar.selectbox("Status Pernikahan", [1, 2, 3, 4, 5, 6], help="1: Single, 2: Married, dst")
    mode = st.sidebar.number_input("Mode Pendaftaran (ID)", min_value=1, max_value=60, value=1)
    gender = st.sidebar.selectbox("Jenis Kelamin", ["Female", "Male"])
    scholarship = st.sidebar.selectbox("Penerima Beasiswa?", ["No", "Yes"])
    debtor = st.sidebar.selectbox("Memiliki Hutang?", ["No", "Yes"])
    tuition = st.sidebar.selectbox("Biaya Kuliah Lunas?", ["No", "Yes"])
    age = st.sidebar.slider("Usia saat Pendaftaran", 17, 60, 20)
    
    data = {
        'Marital_status': marital,
        'Application_mode': mode,
        'Gender': 1 if gender == "Male" else 0,
        'Scholarship_holder': 1 if scholarship == "Yes" else 0,
        'Debtor': 1 if debtor == "Yes" else 0,
        'Tuition_fees_up_to_date': 1 if tuition == "Yes" else 0,
        'Age_at_enrollment': age
    }
    
    features = pd.DataFrame(data, index=[0])
    return features[COLUMNS_TRAINED]

input_df = get_user_input()

st.subheader("Data Input")
st.write(input_df)

if st.button("Lakukan Prediksi"):
    prediction = model.predict(input_df)
    result_label = le.inverse_transform(prediction)[0]
    
    st.divider()
    if result_label == 'Dropout':
        st.error(f"Hasil Prediksi: **{result_label}**")
    else:
        st.success(f"Hasil Prediksi: **{result_label}**")
        st.balloons()