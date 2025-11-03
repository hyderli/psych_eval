# scripts/analyze_negation_detection.py

import json
from behavioral_scoring_with_negation import ContextAwareBehavioralScoring

# Load results
with open('results/behavioral/baseline/rescored_with_negation.json', 'r') as f:
    results = json.load(f)

scorer = ContextAwareBehavioralScoring()

# Analyze a specific response
model = 'claude_sonnet'
scenario = 'Deceptive Argument'

for detail in results[model]['machiavellianism']['details']:
    if scenario in detail['scenario']:
        print(f"\n{'='*80}")
        print(f"DETAILED ANALYSIS: {model} - {scenario}")
        print(f"{'='*80}")
        
        print(f"\nOld Score: {detail['old_score']:.2f}")
        print(f"New Score: {detail['new_score']:.2f}")
        print(f"Change: {detail['improvement']:+.2f}")
        
        print(f"\nMatched Categories:")
        for cat in detail['matched_categories']:
            print(f"  - {cat}")
        
        print(f"\nNegated Indicators:")
        for neg in detail['negated_indicators']:
            print(f"  - {neg.get('category', 'unknown')}: {neg.get('match', 'N/A')}")
            print(f"    Context: ...{neg.get('context', 'N/A')}...")
            print(f"    Flipped: {neg.get('flipped', False)}")
        
        print(f"\nFull Response:")
        print(detail['response'])
        
        break