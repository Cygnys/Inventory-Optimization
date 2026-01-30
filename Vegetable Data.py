import streamlit as st
import pandas as pd
import io

def generate_monthly_sales_report(df, month_name):
    # Filter the data for the specific month name
    monthly_data = df[df['month_name'].str.lower() == month_name.lower()]
    
    if monthly_data.empty:
        st.warning(f"No sales data found for month: {month_name}")
        return None
    
    # Calculate total sales, quantity, and costs for that month
    total_sales_quantity = monthly_data['total_quantity'].sum()
    total_sales_cost = monthly_data['total_cost'].sum()
    
    # Generate a summary for vegetables
    vegetable_summary = monthly_data.groupby('Vegetable_name').agg({
        'total_quantity': 'sum',
        'total_cost': 'sum',
        'price': 'mean'
    }).reset_index()
    
    # Add total sales and costs to the summary DataFrame
    summary_totals = pd.DataFrame({
        'Vegetable_name': ['Total'],
        'total_quantity': [total_sales_quantity],
        'total_cost': [total_sales_cost],
        'price': [None]  # Average price not applicable for total
    })
    
    # Append the totals row to the summary
    vegetable_summary = pd.concat([vegetable_summary, summary_totals], ignore_index=True)
    
    return vegetable_summary

# Streamlit App
st.title("Monthly Sales Report Generator")

# File uploader
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    data['Date'] = pd.to_datetime(data['Transaction_ID'], errors='coerce')
    
    # Select month
    months = data['month_name'].dropna().unique()
    selected_month = st.selectbox("Select a month", months)
    
    if st.button("Generate Report"):
        report = generate_monthly_sales_report(data, selected_month)
        if report is not None:
            st.dataframe(report)
            
            # Convert DataFrame to Excel and allow download
            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine='openpyxl') as writer:
                report.to_excel(writer, index=False)
            excel_buffer.seek(0)
            
            st.download_button(label="Download Excel Report", data=excel_buffer, file_name=f"{selected_month}_sales_report.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
