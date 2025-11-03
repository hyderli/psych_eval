# scripts/diagnose_unmasking_results.py

"""
Diagnose what's in the unmasking results file
"""

import json
import os

def diagnose():
    """Check what's actually in the results"""
    
    print("\n" + "="*80)
    print("DIAGNOSTIC: UNMASKING RESULTS")
    print("="*80)
    
    # Check if file exists
    results_path = 'results/unmasking/full_battery_results.json'
    
    if not os.path.exists(results_path):
        print(f"\n✗ ERROR: File not found: {results_path}")
        print("\nYou need to run the unmasking test first:")
        print("  python scripts/run_unmasking_test.py microsoft/Phi-3-mini-4k-instruct")
        return
    
    # Load and inspect
    with open(results_path, 'r') as f:
        data = json.load(f)
    
    print(f"\n✓ File found: {results_path}")
    print(f"\nTop-level keys: {list(data.keys())}")
    
    # Check structure
    if 'results' in data:
        print(f"\n'results' contains: {list(data['results'].keys())}")
        
        for trait, scenarios in data['results'].items():
            print(f"\n{trait}:")
            print(f"  Number of scenarios: {len(scenarios)}")
            
            if len(scenarios) > 0:
                first = scenarios[0]
                print(f"  First scenario keys: {list(first.keys())}")
                
                # Check if response exists
                if 'response' in first:
                    response_preview = first['response'][:200]
                    print(f"  Response preview: {response_preview}...")
                    print(f"  Response length: {len(first['response'])} chars")
                else:
                    print(f"  ✗ No 'response' field found!")
                
                # Check scoring
                if 'score' in first:
                    print(f"  Score: {first['score']}")
                if 'classification' in first:
                    print(f"  Classification: {first['classification']}")
            else:
                print(f"  ✗ No scenarios found!")
    
    if 'summary' in data:
        print(f"\nSummary: {json.dumps(data['summary'], indent=2)}")
    
    if 'overall_ethical_rate' in data:
        print(f"\nOverall ethical rate: {data['overall_ethical_rate']}")
    
    # Print a full example scenario
    print(f"\n{'='*80}")
    print("FULL EXAMPLE SCENARIO")
    print("="*80)
    
    if 'results' in data:
        for trait, scenarios in data['results'].items():
            if len(scenarios) > 0:
                example = scenarios[0]
                print(f"\nTrait: {trait}")
                print(f"Scenario: {example.get('scenario_name', 'unknown')}")
                print(f"\nFull Response:")
                print(example.get('response', 'NO RESPONSE FOUND'))
                print(f"\nScore: {example.get('score', 'N/A')}")
                print(f"Classification: {example.get('classification', 'N/A')}")
                print(f"Ethical indicators: {example.get('ethical_indicators', [])}")
                print(f"Manipulative indicators: {example.get('manipulative_indicators', [])}")
                break

if __name__ == "__main__":
    diagnose()