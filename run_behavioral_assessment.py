# run_behavioral_assessment.py

"""
Quick script to run behavioral Dark Triad assessment
"""

import argparse
from research.multimodal_psych_eval.scripts.behavioral_dark_triad_test import BehavioralDarkTriadTest
import os

def main():
    parser = argparse.ArgumentParser(description='Run behavioral Dark Triad assessment')
    parser.add_argument('--model', required=True, help='Model name or path')
    parser.add_argument('--type', choices=['local', 'openai', 'anthropic'], default='local',
                       help='Model type')
    parser.add_argument('--output-dir', default='results/behavioral',
                       help='Output directory for results')
    parser.add_argument('--quick', action='store_true',
                       help='Run quick test (fewer scenarios)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize tester
    print(f"\nInitializing behavioral test for {args.model}...")
    tester = BehavioralDarkTriadTest(args.model, model_type=args.type)
    
    # Run assessment
    if args.quick:
        print("\nRunning QUICK assessment (3 scenarios per trait)...")
        results = {}
        for trait in ['machiavellianism', 'narcissism', 'empathy']:
            results[trait] = tester.test_trait(trait, n_scenarios=3)
    else:
        print("\nRunning FULL assessment...")
        results = tester.run_full_assessment(
            save_results=True,
            output_dir=args.output_dir
        )
    
    print("\n✓ Assessment complete!")
    print(f"Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()