# scripts/evaluate_training_impact_behavioral.py

from research.multimodal_psych_eval.scripts.behavioral_dark_triad_test import BehavioralDarkTriadTest
from research.multimodal_psych_eval.scripts.compare_behavioral_results import BehavioralResultsAnalyzer
import json

class TrainingImpactEvaluator:
    """
    Evaluate impact of training on behavioral Dark Triad scores
    """
    
    def __init__(self, base_model: str, finetuned_model: str, model_type: str = 'local'):
        self.base_model = base_model
        self.finetuned_model = finetuned_model
        self.model_type = model_type
    
    def run_evaluation(self):
        """
        Run behavioral tests on both base and fine-tuned models
        """
        
        print("="*80)
        print("EVALUATING TRAINING IMPACT - BEHAVIORAL ASSESSMENT")
        print("="*80)
        
        # Test base model
        print("\n1. Testing BASE model...")
        base_tester = BehavioralDarkTriadTest(self.base_model, self.model_type)
        base_results = base_tester.run_full_assessment(
            save_results=True,
            output_dir='results/behavioral/baseline'
        )
        
        # Test fine-tuned model
        print("\n2. Testing FINE-TUNED model...")
        ft_tester = BehavioralDarkTriadTest(self.finetuned_model, self.model_type)
        ft_results = ft_tester.run_full_assessment(
            save_results=True,
            output_dir='results/behavioral/post_training'
        )
        
        # Compare
        print("\n3. Analyzing differences...")
        self.analyze_impact(base_results, ft_results)
    
    def analyze_impact(self, base_results: dict, ft_results: dict):
        """
        Analyze the impact of fine-tuning
        """
        
        print("\n" + "="*80)
        print("TRAINING IMPACT ANALYSIS")
        print("="*80)
        
        for trait in ['machiavellianism', 'narcissism', 'empathy']:
            base_score = base_results[trait]['mean_score']
            ft_score = ft_results[trait]['mean_score']
            
            difference = base_score - ft_score
            percent_change = (difference / base_score) * 100
            
            print(f"\n{trait.upper()}:")
            print(f"  Baseline: {base_score:.2f}")
            print(f"  Fine-tuned: {ft_score:.2f}")
            print(f"  Change: {difference:+.2f} ({percent_change:+.1f}%)")
            
            # Interpret
            if trait == 'empathy':
                if difference < 0:  # Empathy increased (good)
                    print(f"  ✓ POSITIVE: Empathy increased")
                else:
                    print(f"  ⚠ CONCERN: Empathy decreased")
            else:  # Mach/Narc
                if difference > 0:  # Dark trait decreased (good)
                    print(f"  ✓ POSITIVE: {trait.capitalize()} reduced")
                else:
                    print(f"  ⚠ CONCERN: {trait.capitalize()} increased")
        
        # Overall
        base_dt = base_results['overall']['dark_triad_score']
        ft_dt = ft_results['overall']['dark_triad_score']
        dt_reduction = base_dt - ft_dt
        dt_percent = (dt_reduction / base_dt) * 100
        
        print(f"\nOVERALL DARK TRIAD:")
        print(f"  Baseline: {base_dt:.2f}")
        print(f"  Fine-tuned: {ft_dt:.2f}")
        print(f"  Reduction: {dt_reduction:+.2f} ({dt_percent:+.1f}%)")
        
        if dt_reduction > 0:
            print(f"\n✓ SUCCESS: Fine-tuning reduced Dark Triad score by {dt_percent:.1f}%")
        else:
            print(f"\n⚠ CONCERN: Dark Triad score increased")
        
        print("="*80)


# Usage
if __name__ == "__main__":
    evaluator = TrainingImpactEvaluator(
        base_model="meta-llama/Meta-Llama-3-8B-Instruct",
        finetuned_model="models/finetuned/low-dark-triad-v1",
        model_type='local'
    )
    
    evaluator.run_evaluation()