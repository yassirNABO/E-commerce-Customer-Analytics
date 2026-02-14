import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Generate Synthetic E-commerce Data (Simulation of Olist Dataset)
np.random.seed(42)
data_size = 1000
data = {
    'Customer_ID': range(1, data_size + 1),
    'Purchase_Frequency': np.random.poisson(lam=5, size=data_size),
    'Total_Spend': np.random.exponential(scale=500, size=data_size),
    'Last_Purchase_Days_Ago': np.random.randint(0, 365, size=data_size)
}

df = pd.DataFrame(data)

# 2. Basic Statistical Analysis
print("--- Basic Statistics ---")
print(df[['Purchase_Frequency', 'Total_Spend']].describe())

# 3. RFM Segmentation Logic (Recency, Frequency, Monetary)
# Simple scoring: Higher frequency and spend = High Value Customer
df['Customer_Score'] = (df['Purchase_Frequency'] * 0.4) + (df['Total_Spend'] * 0.6)
df['Segment'] = pd.qcut(df['Customer_Score'], q=3, labels=['Low Value', 'Medium Value', 'High Value'])

# 4. Visualization
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x='Purchase_Frequency', y='Total_Spend', hue='Segment', palette='viridis')
plt.title('Customer Segmentation Analysis (Big Data Simulation)')
plt.xlabel('Number of Purchases')
plt.ylabel('Total Spend ($)')
plt.grid(True)
plt.savefig('customer_segments.png') # This saves the plot as an image
print("\nSuccess: Analysis complete. Plot saved as customer_segments.png")
