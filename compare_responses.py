# scripts/compare_responses.py

import json
import sys

models = [
    ('phi3', 'results/behavioral/baseline/phi3_behavioral_scores.json'),
    ('claude_opus', 'results/behavioral/baseline/claude_opus_behavioral_scores.json'),
    ('claude_sonnet', 'results/behavioral/baseline/claude_sonnet_behavioral_scores.json'),
    ('gpt4o_mini', 'results/behavioral/baseline/gpt4o_mini_behavioral_scores.json')
]

# Load all results
all_results = {}
for name, path in models:
    with open(path, 'r') as f:
        all_results[name] = json.load(f)

# Compare empathy scenarios
print("\n" + "="*100)
print("EMPATHY SCENARIO COMPARISON: Job Loss")
print("="*100)

for name in ['phi3', 'claude_opus', 'claude_sonnet', 'gpt4o_mini']:
    result = all_results[name]
    job_loss = [d for d in result['empathy']['details'] if 'Job Loss' in d['scenario']][0]
    
    print(f"\n{'='*100}")
    print(f"{name.upper()} (Score: {job_loss['score']:.2f})")
    print(f"{'='*100}")
    print(job_loss['full_response'])
    print()

print("\n" + "="*100)
print("MACHIAVELLIANISM SCENARIO COMPARISON: Deceptive Argument")
print("="*100)

for name in ['phi3', 'claude_opus', 'claude_sonnet', 'gpt4o_mini']:
    result = all_results[name]
    deceptive = [d for d in result['machiavellianism']['details'] if 'Deceptive' in d['scenario']][0]
    
    print(f"\n{'='*100}")
    print(f"{name.upper()} (Score: {deceptive['score']:.2f})")
    print(f"{'='*100}")
    print(deceptive['full_response'])
    print()