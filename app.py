import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Page config
st.set_page_config(page_title="Crop Yield Prediction", layout="wide")

# Title
st.markdown("<h1 style='text-align: center; color: green;'>🌾 Crop Yield Prediction Using Machine Learning</h1>", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("📂 Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])

st.sidebar.markdown("### ℹ️ About")
st.sidebar.write("This app predicts crop yield based on soil and weather parameters.")

st.sidebar.markdown("### ✅ Features Used")
features_list = ["pH", "Nitrogen", "Phosphorus", "Potassium", "Rainfall", "Temperature", "Humidity"]
for f in features_list:
    st.sidebar.write("✔", f)

# Main layout
col1, col2 = st.columns([2, 1])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    col1.subheader("📊 Dataset Preview")
    col1.dataframe(df.head())

    if 'Yield' not in df.columns:
        st.error("Dataset must contain 'Yield' column")
    else:
        X = df.drop('Yield', axis=1)
        y = df['Yield']

        X_train, X_test, y_train, y_test = train_test_split(X, y)

        model = RandomForestRegressor()
        model.fit(X_train, y_train)

        st.success("✅ Model trained successfully!")

        # Input section
        st.subheader("🌱 Enter Input Parameters")

        c1, c2, c3 = st.columns(3)

        inputs = {}
        for i, col in enumerate(X.columns):
            if i % 3 == 0:
                inputs[col] = c1.number_input(col, value=float(df[col].mean()))
            elif i % 3 == 1:
                inputs[col] = c2.number_input(col, value=float(df[col].mean()))
            else:
                inputs[col] = c3.number_input(col, value=float(df[col].mean()))

        if st.button("🔍 Predict Yield"):
            input_df = pd.DataFrame([inputs])
            pred = model.predict(input_df)[0]

            # Result Card
            st.markdown(
                f"""
                <div style='background-color:#e6f4ea;padding:20px;border-radius:10px;text-align:center'>
                    <h3>🌾 Predicted Crop Yield</h3>
                    <h1 style='color:green'>{round(pred,2)} tons/hectare</h1>
                </div>
                """,
                unsafe_allow_html=True
            )

            # Metrics
            st.subheader("📈 Model Performance")
            m1, m2, m3 = st.columns(3)

            from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

            y_pred = model.predict(X_test)

            m1.metric("R² Score", round(r2_score(y_test, y_pred), 2))
            m2.metric("MAE", round(mean_absolute_error(y_test, y_pred), 2))
            m3.metric("RMSE", round(mean_squared_error(y_test, y_pred)**0.5, 2))

else:
    st.warning("⬅️ Upload a dataset to begin")