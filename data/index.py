import pandas as pd 
import os

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

df_v1 = df[['Pclass','Sex','Age']].copy()

df_v1.to_csv('data/titanic_v1_raw.csv', index = False)

df_v2 = df_v1.copy()

df_v2['Age'] = df_v2['Age'].fillna(df_v2['Age'].mean())

df_v2.to_csv('data/titanic_v2_clean.csv', index = False)

df_v2_2 = pd.read_csv('data/titanic_v2_clean.csv')
df_v3 = pd.get_dummies(df_v2_2, columns=['Sex'], prefix='Sex', dtype=int)
df_v3.to_csv('data/titanic_v3_encoded.csv', index=False)

print(f" Shape: {df_v1.shape}")
print(f" Columns: {list(df_v1.columns)}")
print(f" Valeur manquantes dans Age: {df_v1['Age'].isna().sum()}")

print(f" Missing values in column Age before: {df_v1['Age'].isna().sum()}")
print(f" Missing values in column Age before: {df_v2['Age'].isna().sum()}")
print(f" Mean for the completion: {df_v1['Age'].mean():.2f}")

print(f"   Colonnes: {list(df_v3.columns)}")
print(f"   Shape: {df_v3.shape}")
print(df_v3.head())


