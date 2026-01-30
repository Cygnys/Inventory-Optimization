import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

def process_data(data):
    # Calculate total cost for each transaction
    data['total_cost'] = data['price'] * data['stock_required']
    # Calculate stock difference
    data['stock_difference'] = data['stock_required'] - data['stock_availability'] 
    return data

def main():
    st.title("Supplier Inventory Management")
    
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
        st.write("### Raw Data Preview")
        st.dataframe(data.head())
        
        data = process_data(data)
        restock_vegetables = data[data['stock_availability'] < data['stock_required']]
        
        vegetable_summary = restock_vegetables.groupby('Vegetable_name1').agg(
            total_cost=('total_cost', 'sum'),
            total_stock_required_KG=('stock_required', 'sum'),
            total_stock_available_KG=('stock_availability', 'sum'),
            total_stock_difference_KG=('stock_difference', 'sum')
        ).reset_index()
        
        st.write("### Vegetables That Need Restocking")
        st.dataframe(vegetable_summary)
        
        # Visualization
        st.write("### Total Cost per Vegetable Needing Restock")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(vegetable_summary['Vegetable_name1'], vegetable_summary['total_cost'], color='lightgreen')
        ax.set_xlabel("Vegetable Name")
        ax.set_ylabel("Total Cost")
        ax.set_title("Total Cost per Vegetable Needing Restock")
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        # Download summary as Excel
        output_file = "restock_vegetable_summary.xlsx"
        vegetable_summary.to_excel(output_file, index=False)
        with open(output_file, "rb") as file:
            st.download_button(
                label="Download Summary as Excel",
                data=file,
                file_name=output_file,
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )

if __name__ == "__main__":
    main()
