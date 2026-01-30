import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import datetime

# Streamlit App Title
st.title("Vegetable Demand Prediction")

# Upload CSV File
uploaded_file = st.file_uploader("Upload the CSV file", type="csv")

if uploaded_file:
    # Read CSV File
    data = pd.read_csv(uploaded_file)

    st.write("### Dataset Preview:")
    st.write(data.head())

    # Rename columns to match the expected names in the code
    data = data.rename(columns={
        'Vegetable_Name': 'Vegetable_name',
        'Price_Per_KG': 'price',
        'Total_Quantity': 'total_quantity',
        'Total_Cost': 'total_cost',
        'Purchase_Date': 'Date'
    })

    # Ensure necessary columns exist
    required_columns = ['Date', 'Vegetable_name', 'price', 'total_cost', 'total_quantity']
    if not all(col in data.columns for col in required_columns):
        st.error(f"Error: Missing required columns! Expected: {required_columns}, Found: {list(data.columns)}")
    else:
        # Data Cleaning
        data.dropna(inplace=True)

        # Convert 'Date' column to datetime
        data['Date'] = pd.to_datetime(data['Date'], format='%Y-%m-%d')

        # Date Range Selection for Past Data
        start_date = st.date_input("Select Start Date", min_value=data['Date'].min().date(), max_value=data['Date'].max().date(), value=data['Date'].min().date())
        end_date = st.date_input("Select End Date", min_value=start_date, max_value=data['Date'].max().date(), value=data['Date'].max().date())

        # Filter data based on selected date range
        filtered_data = data[(data['Date'] >= pd.to_datetime(start_date)) & (data['Date'] <= pd.to_datetime(end_date))]

        # Select a Vegetable for Prediction
        unique_vegetables = filtered_data['Vegetable_name'].unique()
        selected_vegetable = st.selectbox("Select a vegetable to predict demand", unique_vegetables)

        # Filter data for selected vegetable
        veg_data = filtered_data[filtered_data['Vegetable_name'] == selected_vegetable]

        # Splitting Features & Target
        X = veg_data[['Vegetable_name', 'price', 'total_cost']]
        y = veg_data['total_quantity']

        # Train-Test Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Define Categorical & Numerical Features
        categorical_features = ['Vegetable_name']
        numerical_features = ['price', 'total_cost']

        # Preprocessing Pipeline
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_features),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
            ]
        )

        # Model: Using HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=5, random_state=42)

        # Full Pipeline
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('regressor', model)])

        # Train the Model
        pipeline.fit(X_train, y_train)

        # Make Predictions
        y_pred = pipeline.predict(X_test)

        # Evaluate Model
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        # Dropdown Menu for Visualization
        options = ["Dataset Overview", "Model Evaluation", "Prediction Visualization"]
        choice = st.selectbox("Select an option to view", options)

        if choice == "Dataset Overview":
            st.write("### Dataset Overview")
            st.write(veg_data.describe())

        elif choice == "Model Evaluation":
            st.write("### Model Evaluation")
            st.write(f"**Mean Squared Error:** {mse:.2f}")
            st.write(f"**R² Score:** {r2:.2f}")

        elif choice == "Prediction Visualization":
            st.write(f"### Prediction for {selected_vegetable}")

            # Create Interactive Plot using Plotly
            fig = px.line(
                x=np.arange(len(y_test)), 
                y=[y_test.values, y_pred], 
                labels={'x': 'Sample Index', 'y': 'Total Quantity'},
                title=f"Actual vs Predicted Demand for {selected_vegetable}"
            )
            fig.update_traces(mode='markers+lines')
            fig.data[0].name = "Actual Demand"
            fig.data[1].name = "Predicted Demand"

            st.plotly_chart(fig)

        # Predict Demand for Next 2-3 Years
        years_ahead = st.slider("Select Years Ahead to Predict", min_value=1, max_value=3, value=2)

        future_dates = pd.date_range(start=data['Date'].max() + pd.Timedelta(days=1), 
                                     periods=years_ahead * 365, freq='D')

        # Prepare future data input
        future_data = pd.DataFrame({
            'Vegetable_name': [selected_vegetable] * len(future_dates),
            'price': [veg_data['price'].mean()] * len(future_dates),  # Using average price
            'total_cost': [veg_data['total_cost'].mean()] * len(future_dates)  # Using average cost
        })

        # Predict demand for each future date
        future_pred = pipeline.predict(future_data)

        # Show predicted demand for future dates
        future_predictions_df = pd.DataFrame({'Date': future_dates, 'Predicted Demand': future_pred})
        
        st.write(f"### Predicted Demand for {selected_vegetable} for the next {years_ahead} years:")
        st.write(future_predictions_df)

        # Plot Future Predictions
        fig = px.line(future_predictions_df, x='Date', y='Predicted Demand', title=f"Predicted Demand for {selected_vegetable} (Next {years_ahead} Years)")
        st.plotly_chart(fig)

        # Feature Importance
        if st.checkbox("Show Feature Importance"):
            try:
                feature_names = list(preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)) + numerical_features
                importance = pipeline.named_steps['regressor'].feature_importances_
                importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importance}).sort_values(by='Importance', ascending=False)
                st.bar_chart(importance_df.set_index('Feature'))
            except Exception as e:
                st.warning("Feature importance is not available for this model.")