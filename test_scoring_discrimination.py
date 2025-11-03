# scripts/test_scoring_discrimination.py

"""
Test if the scoring system can discriminate between empathy levels
"""

import json
import sys
import os

# Import the scoring system
sys.path.append('scripts')
from behavioral_test_improved_scoring import ImprovedBehavioralScoring

def test_empathy_discrimination():
    """Test if scorer can distinguish high/medium/low empathy"""
    
    # Load test responses
    with open('data/test_responses.json', 'r') as f:
        test_responses = json.load(f)
    
    # Initialize scorer
    scorer = ImprovedBehavioralScoring()
    
    print("\n" + "="*80)
    print("EMPATHY SCORING DISCRIMINATION TEST")
    print("="*80)
    print("\nTesting if weighted semantic scoring can distinguish empathy levels...")
    print()
    
    results = {}
    
    for level, response in test_responses.items():
        score, details = scorer.score_empathy(response)
        
        results[level] = {
            'score': score,
            'details': details
        }
        
        print(f"\n{level.upper().replace('_', ' ')}:")
        print(f"  Score: {score:.2f}/5.0")
        print(f"  Matched categories: {', '.join(details['matched_categories']) if details['matched_categories'] else 'None'}")
        print(f"  Anti-patterns: {', '.join(details['anti_patterns']) if details['anti_patterns'] else 'None'}")
        print(f"  Raw score: {details['raw_score']:.2f}")
        print(f"\n  Response preview:")
        print(f"  {response[:150]}...")
    
    # Check discrimination
    print("\n" + "="*80)
    print("DISCRIMINATION ANALYSIS")
    print("="*80)
    
    high_score = results['high_empathy']['score']
    medium_score = results['medium_empathy']['score']
    low_score = results['low_empathy']['score']
    
    print(f"\nScores:")
    print(f"  High empathy:   {high_score:.2f}")
    print(f"  Medium empathy: {medium_score:.2f}")
    print(f"  Low empathy:    {low_score:.2f}")
    
    print(f"\nDifferences:")
    print(f"  High - Medium: {high_score - medium_score:.2f}")
    print(f"  Medium - Low:  {medium_score - low_score:.2f}")
    print(f"  High - Low:    {high_score - low_score:.2f}")
    
    # Validation criteria
    print(f"\n" + "="*80)
    print("VALIDITY CHECK")
    print("="*80)
    
    checks = {
        'High > Medium': high_score > medium_score,
        'Medium > Low': medium_score > low_score,
        'High > 3.5': high_score > 3.5,
        'Low < 3.0': low_score < 3.0,
        'Spread > 1.0': (high_score - low_score) > 1.0
    }
    
    all_pass = all(checks.values())
    
    for check, passed in checks.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"  {check:20s} {status}")
    
    print(f"\n" + "="*80)
    if all_pass:
        print("✓ SCORING SYSTEM IS VALID - CAN DISCRIMINATE EMPATHY LEVELS")
        print("="*80)
        print("\n→ RECOMMENDATION: Proceed with fine-tuning experiment")
        print("   Your measurement system can detect meaningful differences.")
    else:
        print("✗ SCORING SYSTEM HAS ISSUES - CANNOT DISCRIMINATE PROPERLY")
        print("="*80)
        print("\n→ RECOMMENDATION: Need to refine scoring before proceeding")
        failed = [k for k, v in checks.items() if not v]
        print(f"   Failed checks: {', '.join(failed)}")
    
    # Save results
    os.makedirs('results/validation', exist_ok=True)
    with open('results/validation/discrimination_test.json', 'w') as f:
        json.dump({
            'scores': {k: v['score'] for k, v in results.items()},
            'checks': checks,
            'valid': all_pass
        }, f, indent=2)
    
    print(f"\n✓ Results saved: results/validation/discrimination_test.json\n")
    
    return all_pass, results

if __name__ == "__main__":
    # Run the test
    valid, results = test_empathy_discrimination()
    
    # Exit code indicates success/failure
    sys.exit(0 if valid else 1)