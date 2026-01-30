import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from pyECLAT import ECLAT
import itertools

# Streamlit App Title
st.title("Vegetable Basket Association Rules")

# Sidebar for file upload
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

# Sidebar for Algorithm Selection
algorithm = st.sidebar.selectbox("Select Algorithm", ["Apriori", "FP-Growth", "ECLAT"])

if uploaded_file:
    # Load dataset
    data = pd.read_csv(uploaded_file)
    st.subheader("Dataset Overview")
    st.dataframe(data.head())

    # Preprocess for one-hot encoding
    veg_columns = ['Vegetable_name1', 'Vegetable_name2', 'Vegetable_name3', 'Vegetable_name4', 'Vegetable_name5']
    basket = data.melt(id_vars=['Transaction_ID'], value_vars=veg_columns, 
                       var_name='Veg_Type', value_name='Vegetable_name')
    basket = basket.dropna(subset=['Vegetable_name']).reset_index(drop=True)
    basket_encoded = pd.get_dummies(basket['Vegetable_name'])
    basket_encoded['Transaction_ID'] = basket['Transaction_ID']
    basket_final = basket_encoded.groupby('Transaction_ID').max()

    # Run selected algorithm
    if algorithm == "Apriori":
        frequent_itemsets = apriori(basket_final, min_support=0.02, use_colnames=True)
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

    elif algorithm == "FP-Growth":
        frequent_itemsets = fpgrowth(basket_final, min_support=0.02, use_colnames=True)
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1)

    elif algorithm == "ECLAT":
        eclat_data = data[veg_columns].values.tolist()

        eclat_df = pd.DataFrame(eclat_data)

        eclat_instance = ECLAT(data=eclat_df, verbose=False)
        eclat_result = eclat_instance.fit(
            min_support=0.02,
            min_combination=1,
            max_combination=3
        )

        # Handle tuple return safely
        if isinstance(eclat_result, tuple):
            eclat_rules = eclat_result[0]   # actual itemsets dict
        else:
            eclat_rules = eclat_result


        # Convert frequent itemsets
        frequent_itemsets = pd.DataFrame(
            [(itemset, support) for itemset, support in eclat_rules.items()],
            columns=['itemsets', 'support']
        )

        # Manual rule generation
        transactions_list = [set(filter(pd.notna, t)) for t in eclat_data]
        total_transactions = len(transactions_list)
        rules_data = []

        for itemset, support in eclat_rules.items():
            if len(itemset) > 1:
                for antecedent_size in range(1, len(itemset)):
                    for antecedent in itertools.combinations(itemset, antecedent_size):
                        consequent = tuple(set(itemset) - set(antecedent))
                        if consequent:
                            antecedent_count = sum(
                                set(antecedent).issubset(t) for t in transactions_list
                            )
                            rule_count = sum(
                                set(itemset).issubset(t) for t in transactions_list
                            )
                            consequent_count = sum(
                                set(consequent).issubset(t) for t in transactions_list
                            )

                            confidence = rule_count / antecedent_count if antecedent_count else 0
                            lift = confidence / (consequent_count / total_transactions) if consequent_count else 0

                            rules_data.append([
                                antecedent, consequent, support, confidence, lift
                            ])

        rules = pd.DataFrame(
            rules_data,
            columns=['antecedents', 'consequents', 'support', 'confidence', 'lift']
        )

    # Display Frequent Itemsets
    st.subheader("Frequent Itemsets")
    st.write(frequent_itemsets)

    # Display Rules if available
    if not rules.empty:
        st.subheader("Association Rules")
        st.write(rules.sort_values('lift', ascending=False))

    # Chart selection
    chart_option = st.selectbox("Select Chart", 
                                ("Support vs Confidence", "Lift vs Confidence", "Top 10 Frequent Itemsets"))

    if not rules.empty:
        if chart_option == "Support vs Confidence":
            st.subheader("Support vs Confidence")
            plt.figure(figsize=(10, 6))
            sns.scatterplot(x=rules['support'], y=rules['confidence'], hue=rules['lift'], palette='coolwarm', alpha=0.7, s=100)
            plt.title('Support vs Confidence')
            plt.xlabel('Support')
            plt.ylabel('Confidence')
            plt.legend(title='Lift')
            plt.grid(True)
            st.pyplot(plt)

        elif chart_option == "Lift vs Confidence":
            st.subheader("Lift vs Confidence")
            plt.figure(figsize=(10, 6))
            sns.scatterplot(x=rules['lift'], y=rules['confidence'], hue=rules['support'], palette='viridis', alpha=0.7, s=100)
            plt.title('Lift vs Confidence')
            plt.xlabel('Lift')
            plt.ylabel('Confidence')
            plt.legend(title='Support')
            plt.grid(True)
            st.pyplot(plt)

    if chart_option == "Top 10 Frequent Itemsets":
        st.subheader("Top 10 Frequent Itemsets")
        frequent_itemsets_sorted = frequent_itemsets.sort_values(by='support', ascending=False)
        frequent_itemsets_sorted.set_index('itemsets').head(10).plot(kind='bar', figsize=(10, 6), color='skyblue', edgecolor='black')
        plt.title('Top 10 Frequent Itemsets')
        plt.xlabel('Itemsets')
        plt.ylabel('Support')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(plt)

else:
    st.info("Please upload a CSV file to get started.")
