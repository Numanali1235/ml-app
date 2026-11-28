"""Turns raw_healthcare_data.csv into a clean, all-numeric data.csv (run once)."""
import json

import pandas as pd

df = pd.read_csv('raw_healthcare_data.csv').drop_duplicates()

# useless columns: identifiers and personal information
df = df.drop(columns=['patient_id', 'first_name', 'last_name', 'phone', 'email'])

# two simple features made from the dates
adm = pd.to_datetime(df['admission_date'])
dis = pd.to_datetime(df['discharge_date'])
df['length_of_stay'] = (dis - adm).dt.days.clip(lower=0)
df['admission_month'] = adm.dt.month
df = df.drop(columns=['admission_date', 'discharge_date'])

# text columns -> numbers (the mapping is saved so the app can show the real names)
encoders = {}
for col in ['gender', 'department', 'diagnosis', 'treatment']:
    names = sorted(df[col].unique())
    encoders[col] = names                      # position in the list = the number
    df[col] = df[col].map({n: i for i, n in enumerate(names)})

df = df.dropna()
cols = ['age', 'gender', 'department', 'diagnosis', 'treatment',
        'length_of_stay', 'admission_month', 'bill_amount', 'status']
df[cols].to_csv('data.csv', index=False)
with open('encoders.json', 'w') as f:
    json.dump(encoders, f, indent=2)
print('data.csv:', df[cols].shape, '| missing:', int(df[cols].isna().sum().sum()))
print(df['status'].value_counts().to_string())
