import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Set the style for plots (using a dark background with white gridlines)
sns.set_theme(style="darkgrid", palette="muted")

# Streamlit app title
st.title("Vegetable Sales Dashboard")

# Add an image to the sidebar or main section
# st.sidebar.image("vegetables.jpg", caption="Fresh Vegetables", use_container_width=True)

# Sidebar for file upload
st.sidebar.header("Upload Dataset")
uploaded_file = st.sidebar.file_uploader("Choose a CSV file", type="csv")

if uploaded_file:
    # Load the CSV file into a DataFrame
    data = pd.read_csv(uploaded_file)

    # Display the first few rows of the dataset
    st.subheader("Dataset Overview")
    st.dataframe(data.head())

    # Select visualization options
    st.sidebar.header("Visualization Options")
    vis_option = st.sidebar.selectbox(
        "Select a visualization to display",
        [
            "Total Quantity Sold per Vegetable",
            "Total Cost per Restaurant",
            "Average Price per Vegetable",
            "Sales Trend Over Months",
            "Total Cost Distribution",
            "Correlation Heatmap",
        ],
    )

    # Generate visualizations based on the selected option
    st.subheader(vis_option)

    if vis_option == "Total Quantity Sold per Vegetable":
        plt.figure(figsize=(10, 6))
        sns.barplot(x="Vegetable_name", y="total_quantity", data=data, estimator=sum, palette="Blues_d")
        plt.title("Total Quantity Sold per Vegetable", fontsize=16, fontweight='bold', color='darkblue')
        plt.xlabel("Vegetable Name", fontsize=12, fontweight='bold', color='darkblue')
        plt.ylabel("Total Quantity Sold", fontsize=12, fontweight='bold', color='darkblue')
        plt.xticks(rotation=45, fontsize=10)
        plt.yticks(fontsize=10)
        st.pyplot(plt)

    elif vis_option == "Total Cost per Restaurant":
        plt.figure(figsize=(10, 6))
        sns.barplot(x="restaurant_name", y="total_cost", data=data, estimator=sum, palette="Greens_d")
        plt.title("Total Cost per Restaurant", fontsize=16, fontweight='bold', color='darkgreen')
        plt.xlabel("Restaurant Name", fontsize=12, fontweight='bold', color='darkgreen')
        plt.ylabel("Total Cost", fontsize=12, fontweight='bold', color='darkgreen')
        plt.xticks(rotation=45, fontsize=10)
        plt.yticks(fontsize=10)
        st.pyplot(plt)

    elif vis_option == "Average Price per Vegetable":
        plt.figure(figsize=(10, 6))
        sns.barplot(x="Vegetable_name", y="price", data=data, estimator="mean", palette="Purples_d")
        plt.title("Average Price per Vegetable", fontsize=16, fontweight='bold', color='purple')
        plt.xlabel("Vegetable Name", fontsize=12, fontweight='bold', color='purple')
        plt.ylabel("Average Price", fontsize=12, fontweight='bold', color='purple')
        plt.xticks(rotation=45, fontsize=10)
        plt.yticks(fontsize=10)
        st.pyplot(plt)

    elif vis_option == "Sales Trend Over Months":
        plt.figure(figsize=(10, 6))
        sns.lineplot(x="month_name", y="total_quantity", data=data, estimator=sum, ci=None, marker="o", color="orange")
        plt.title("Sales Trend Over Months", fontsize=16, fontweight='bold', color='darkorange')
        plt.xlabel("Month", fontsize=12, fontweight='bold', color='darkorange')
        plt.ylabel("Quantity Sold", fontsize=12, fontweight='bold', color='darkorange')
        plt.xticks(rotation=45, fontsize=10)
        plt.yticks(fontsize=10)
        st.pyplot(plt)

    elif vis_option == "Total Cost Distribution":
        plt.figure(figsize=(10, 6))
        sns.histplot(data["total_cost"], bins=20, kde=True, color="steelblue", edgecolor="black")
        plt.title("Total Cost Distribution", fontsize=16, fontweight='bold', color='steelblue')
        plt.xlabel("Total Cost", fontsize=12, fontweight='bold', color='steelblue')
        plt.ylabel("Frequency", fontsize=12, fontweight='bold', color='steelblue')
        st.pyplot(plt)

    elif vis_option == "Correlation Heatmap":
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            data[["price", "total_quantity", "total_cost"]].corr(),
            annot=True,
            cmap="coolwarm",
            linewidths=0.5,
            annot_kws={"size": 12, "weight": "bold", "color": "black"}
        )
        plt.title("Correlation between Price, Quantity Sold, and Total Cost", fontsize=16, fontweight='bold', color='darkred')
        st.pyplot(plt)

else:
    st.info("Please upload a CSV file to get started.")

# Add an image to the main section (e.g., header or footer)
# st.image("dashboard.jpg", caption="Vegetable Sales Insights", use_container_width=True)