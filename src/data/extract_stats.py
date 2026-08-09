import pandas as pd
import json

df = pd.read_csv('data/raw/ai4i2020.csv')

# Machine Types
type_counts = df['Type'].value_counts(normalize=True).to_dict()

# Numerical stats
num_cols = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
stats = df[num_cols].describe().to_dict()

# Correlations
corr = df[num_cols].corr().to_dict()

# Baseline generation logic:
# Air temp affects Process temp heavily
# Rotational speed affects Torque inversely

out = {
    'types': type_counts,
    'stats': stats,
    'correlations': corr
}

with open('artifacts/dataset_stats.json', 'w') as f:
    json.dump(out, f, indent=4)
print("Stats saved.")
