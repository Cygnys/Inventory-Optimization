import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules

# Set the Streamlit app title
st.title("Vegetable Basket Association Rules")

# Sidebar for uploading CSV file
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file:
    # Load and display the uploaded dataset
    data = pd.read_csv(uploaded_file)
    st.subheader("Dataset Overview")
    st.dataframe(data.head())

    # Preprocess the data for basket format (one-hot encoding)
    veg_columns = ['Vegetable_name1', 'Vegetable_name2', 'Vegetable_name3', 'Vegetable_name4', 'Vegetable_name5']
    basket = data.melt(id_vars=['Transaction_ID'], value_vars=veg_columns, var_name='Veg_Type', value_name='Vegetable_name')

    # Clean data by removing NaN values
    basket = basket.dropna(subset=['Vegetable_name']).reset_index(drop=True)

    # One-hot encode the vegetable purchases
    basket_encoded = pd.get_dummies(basket['Vegetable_name'])

    # Add Transaction_ID back to the encoded data
    basket_encoded['Transaction_ID'] = basket['Transaction_ID']

    # Group by Transaction_ID and take the max (one-hot encoding)
    basket_final = basket_encoded.groupby('Transaction_ID').max()

    # Apply the Apriori algorithm
    frequent_itemsets = apriori(basket_final, min_support=0.02, use_colnames=True)

    # Generate association rules
    num_itemsets = len(frequent_itemsets)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1, num_itemsets=num_itemsets)

    # Display the frequent itemsets and association rules
    st.subheader("Frequent Itemsets")
    st.write(frequent_itemsets)

    st.subheader("Association Rules")
    st.write(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].sort_values('lift', ascending=False))

    # Dropdown menu to select chart type
    chart_option = st.selectbox("Select Chart", 
                                ("Support vs Confidence", "Lift vs Confidence", "Top 10 Frequent Itemsets"))

    # Plot based on the selected chart
    if chart_option == "Support vs Confidence":
        st.subheader("Support vs Confidence")
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=rules['support'], y=rules['confidence'], hue=rules['lift'], palette='coolwarm', alpha=0.7, s=100)
        plt.title('Support vs Confidence', fontsize=16)
        plt.xlabel('Support', fontsize=14)
        plt.ylabel('Confidence', fontsize=14)
        plt.legend(title='Lift', title_fontsize='13', fontsize='11')
        plt.grid(True)
        st.pyplot(plt)

    elif chart_option == "Lift vs Confidence":
        st.subheader("Lift vs Confidence")
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=rules['lift'], y=rules['confidence'], hue=rules['support'], palette='viridis', alpha=0.7, s=100)
        plt.title('Lift vs Confidence', fontsize=16)
        plt.xlabel('Lift', fontsize=14)
        plt.ylabel('Confidence', fontsize=14)
        plt.legend(title='Support', title_fontsize='13', fontsize='11')
        plt.grid(True)
        st.pyplot(plt)

    elif chart_option == "Top 10 Frequent Itemsets":
        st.subheader("Top 10 Frequent Itemsets")
        frequent_itemsets_sorted = frequent_itemsets.sort_values(by='support', ascending=False)
        frequent_itemsets_sorted.set_index('itemsets').head(10).plot(kind='bar', figsize=(10, 6), color='skyblue', edgecolor='black')
        plt.title('Top 10 Frequent Itemsets', fontsize=16)
        plt.xlabel('Itemsets', fontsize=14)
        plt.ylabel('Support', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(plt)

else:
    st.info("Please upload a CSV file to get started.")