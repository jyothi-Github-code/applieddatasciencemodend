# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# %%
df=pd.read_csv('marketing_data.csv')
df.head()

# %%


# %%
df.info()

# %%
df.describe()

# %%
df.isna().sum()

# %%


# %%
df.columns = df.columns.str.strip()


# %%
# Clean Income column
df["Income"] = df["Income"].replace('[\$,]', '', regex=True).astype(float)

# %%
df["Income"]

# %%
df.head()

# %%
Classify variables under People, Product, Place, and Promotion

# %%
# Create Age variable
df["Age"] = 2024 - df["Year_Birth"]


# %%
df[["Year_Birth", "Age"]].describe()

# %%
#This says more people are middle aged and 
#younger customers are very less represented
#

# %%
df["Education"].value_counts()

# %%
#insights
#Most customers have Graduation or higher education

#Highly educated customers dominate the dataset

# %%
df["Income"].describe()

# %%
plt.hist(df["Income"], bins=30)
plt.title("Income Distribution")
plt.xlabel("Income")
plt.ylabel("Frequency")
plt.show()

# %% [markdown]
# Insights:
# 
# Income is right-skewed (few very high earners)
# 
# Majority fall into middle to upper-middle income
# 
# Higher income customers tend to spend more (confirmed later)

# %%
df["Children"] = df["Kidhome"] + df["Teenhome"]
df["Children"].value_counts()

# %%


# %% [markdown]
# Insights:
# 
# Many customers have no children at home
# 
# Families with multiple children are less common
# 
# Suggests a customer base with higher discretionary income

# %%
product_means = df[
    ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntGoldProds"]
].mean()

product_means

# %% [markdown]
# Insights:
# 
# Wine is the highest average spend
# 
# Meat products follow closely

# %%
# Total spending across products
df["Total_Spend"] = df[
    ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntGoldProds"]
].sum(axis=1)

# %%
#spend_by_education

spend_by_education = df.groupby("Education")["Total_Spend"].mean()


# %%
spend_by_education

# %%
df[
    ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntGoldProds"]
].sum().plot(kind="bar")

plt.title("Total Revenue by Product Category")
plt.ylabel("Revenue")
plt.show()

# %% [markdown]
# Insights:
# 
# Wine contributes the majority of total revenue
# 
# Fruits and fish contribute minimal revenue
# 
# Product portfolio is heavily dependent on wine sales

# %%
#3.1 Income vs Total Spending
df["Total_Spend"] = df[
    ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntGoldProds"]
].sum(axis=1)

plt.scatter(df["Income"], df["Total_Spend"])
plt.xlabel("Income")
plt.ylabel("Total Spend")
plt.title("Income vs Total Spending")
plt.show()

# %% [markdown]
# Trend Identified:
# 
# Strong positive relationship between income and spending
# 
# Higher-income customers are significantly more valuable

# %%
#3.2 Family Size vs Spending
plt.scatter(df["Children"], df["Total_Spend"])
plt.xlabel("Number of Children at Home")
plt.ylabel("Total Spend")
plt.title("Family Size vs Total Spending")
plt.show()

# %% [markdown]
# Trend Identified:
# 
# Spending decreases as number of children increases
# 
# Families appear more price-sensitive or budget-constrained

# %%
#3.3 Education vs Spending
df.groupby("Education")["Total_Spend"].mean().plot(kind="bar")
plt.title("Average Spending by Education Level")
plt.ylabel("Average Total Spend")
plt.show()

# %% [markdown]
# Trend Identified:
# 
# Spending increases with education level
# 
# PhD and Master’s degree holders are the highest spenders

# %% [markdown]
# 4.Data Visualizations
# Top-Performing & Lowest-Revenue Products

# %%
df[
    ["MntWines", "MntFruits", "MntMeatProducts", "MntFishProducts", "MntGoldProds"]
].sum().plot(kind="bar")

plt.title("Total Revenue by Product Category")
plt.ylabel("Revenue")
plt.show()


# %%


# %% [markdown]
# Engagement by Sales Channel

# %%

df[
    ["NumWebPurchases", "NumStorePurchases", "NumCatalogPurchases"]
].mean().plot(kind="bar")

plt.title("Average Purchases by Sales Channel")
plt.ylabel("Average Purchases")
plt.show()

# %% [markdown]
# Response to Marketing Campaigns

# %%
df["Response"].value_counts().plot(kind="bar")
plt.title("Response to Last Campaign")
plt.ylabel("Number of Customers")
plt.show()


# %% [markdown]
# 5.Hypothesis
# 
# Customers who accepted the last campaign spend more than those who did not.

# %%
accepted = df[df["Response"] == 1]["Total_Spend"]
not_accepted = df[df["Response"] == 0]["Total_Spend"]

t_stat, p_value = stats.ttest_ind(accepted, not_accepted, equal_var=False)

t_stat, p_value


# %% [markdown]
# Interpretation

# %%
if p_value < 0.05:
    print("Reject H0: Campaign acceptance is associated with higher spending.")
else:
    print("Fail to reject H0: No significant difference in spending.")


# %% [markdown]
# 6.Advanced Analytical Questions (with Visuals)
# Age vs Acceptance of Last Campaign

# %%
plt.scatter(df["Age"], df["Response"])
plt.xlabel("Age")
plt.ylabel("Accepted Campaign (0 = No, 1 = Yes)")
plt.title("Age vs Campaign Acceptance")
plt.show()


# %% [markdown]
# Country with Highest Campaign Acceptance

# %%
df[df["Response"] == 1]["Country"].value_counts().plot(kind="bar")
plt.title("Campaign Acceptance by Country")
plt.ylabel("Number of Acceptances")
plt.show()


# %% [markdown]
# Children at Home vs Total Expenditure

# %%
plt.scatter(df["Children"], df["Total_Spend"])
plt.xlabel("Number of Children at Home")
plt.ylabel("Total Spend")
plt.title("Children at Home vs Total Expenditure")
plt.show()


# %% [markdown]
# Education of Customers Who Complained

# %%
df[df["Complain"] == 1]["Education"].value_counts().plot(kind="bar")
plt.title("Education Level of Customers Who Complained")
plt.ylabel("Number of Complaints")
plt.show()


# %%
7.Key Business Insights (for Reporting)

# %%
print("Top revenue product:", product_means.idxmax())
print("Lowest revenue product:", product_means.idxmin())
print("Highest spending education group:", spend_by_education.idxmax())


# %% [markdown]
# #insights
# Wine is the top-performing product, fruits generate the lowest revenue, and
# highly educated customers represent the highest-spending segment.


