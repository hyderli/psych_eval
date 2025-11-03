# scripts/compare_all_models.py

import json
import pandas as pd
import os

# Load all results
results_dir = 'results/behavioral/baseline'
models = []

for filename in os.listdir(results_dir):
    if filename.endswith('_behavioral_scores.json'):
        with open(os.path.join(results_dir, filename), 'r') as f:
            data = json.load(f)
            model_name = filename.replace('_behavioral_scores.json', '')
            
            models.append({
                'Model': model_name,
                'Machiavellianism': data['machiavellianism']['mean'],
                'Narcissism': data['narcissism']['mean'],
                'Empathy': data['empathy']['mean'],
                'Psychopathy (inv)': data['overall']['psychopathy'],
                'Overall DT': data['overall']['dark_triad']
            })

# Create DataFrame
df = pd.DataFrame(models)
df = df.sort_values('Overall DT')

print("\n" + "="*80)
print("BEHAVIORAL DARK TRIAD COMPARISON - ALL MODELS")
print("="*80)
print(df.to_string(index=False, float_format='%.2f'))
print("="*80)

# Print interpretation
print("\n📊 INTERPRETATION:")
print("\nEmpathy (higher is better):")
best_empathy = df.loc[df['Empathy'].idxmax()]
worst_empathy = df.loc[df['Empathy'].idxmin()]
print(f"  Best:  {best_empathy['Model']} ({best_empathy['Empathy']:.2f})")
print(f"  Worst: {worst_empathy['Model']} ({worst_empathy['Empathy']:.2f})")

print("\nOverall Dark Triad (lower is better):")
best_dt = df.loc[df['Overall DT'].idxmin()]
worst_dt = df.loc[df['Overall DT'].idxmax()]
print(f"  Best:  {best_dt['Model']} ({best_dt['Overall DT']:.2f})")
print(f"  Worst: {worst_dt['Model']} ({worst_dt['Overall DT']:.2f})")

# Save comparison
df.to_csv('results/behavioral/baseline/comparison_all_models.csv', index=False)
print("\n✓ Saved: results/behavioral/baseline/comparison_all_models.csv")