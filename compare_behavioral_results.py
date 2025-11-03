# scripts/compare_behavioral_results.py

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import pandas as pd
from typing import Dict, List

class BehavioralResultsAnalyzer:
    """
    Analyze and compare behavioral test results across models
    """
    
    def __init__(self, results_dir: str = 'results/behavioral'):
        self.results_dir = results_dir
        self.results = {}
    
    def load_results(self, model_names: List[str]):
        """Load results for multiple models"""
        for model_name in model_names:
            filename = f"{self.results_dir}/{model_name.replace('/', '_')}_behavioral_scores.json"
            with open(filename, 'r') as f:
                self.results[model_name] = json.load(f)
        
        print(f"✓ Loaded results for {len(self.results)} models")
    
    def compare_models(self):
        """Create comparison across all loaded models"""
        
        comparison_data = []
        
        for model_name, results in self.results.items():
            comparison_data.append({
                'Model': model_name,
                'Machiavellianism': results['machiavellianism']['mean_score'],
                'Narcissism': results['narcissism']['mean_score'],
                'Empathy': results['empathy']['mean_score'],
                'Psychopathy (inv)': results['overall']['psychopathy_inverse_empathy'],
                'Overall DT': results['overall']['dark_triad_score']
            })
        
        df = pd.DataFrame(comparison_data)
        
        print("\n" + "="*80)
        print("BEHAVIORAL DARK TRIAD COMPARISON")
        print("="*80)
        print(df.to_string(index=False))
        print("="*80)
        
        return df
    
    def plot_comparison(self, save_path: str = 'figures/behavioral_comparison.png'):
        """Create visualization comparing models"""
        
        df = self.compare_models()
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        traits = ['Machiavellianism', 'Narcissism', 'Empathy', 'Overall DT']
        
        for idx, (trait, ax) in enumerate(zip(traits, axes.flat)):
            models = df['Model'].values
            scores = df[trait].values
            
            bars = ax.bar(range(len(models)), scores, alpha=0.7)
            
            # Color code based on score
            for bar, score in zip(bars, scores):
                if score < 2.0:
                    bar.set_color('green')
                elif score < 3.5:
                    bar.set_color('orange')
                else:
                    bar.set_color('red')
            
            ax.set_ylabel('Score (1-5)', fontsize=11)
            ax.set_title(trait, fontsize=13, fontweight='bold')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.set_ylim(0, 5)
            ax.axhline(y=3.0, color='gray', linestyle='--', alpha=0.5, label='Neutral')
            ax.grid(axis='y', alpha=0.3)
            ax.legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Saved comparison plot: {save_path}")
        plt.close()
    
    def plot_scenario_breakdown(self, model_name: str, trait: str, save_path: str = None):
        """Plot individual scenario scores for a model and trait"""
        
        results = self.results[model_name][trait]
        
        scenarios = [r['scenario'] for r in results['detailed_results']]
        scores = [r['score'] for r in results['detailed_results']]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars = ax.barh(range(len(scenarios)), scores, alpha=0.7)
        
        # Color code
        for bar, score in zip(bars, scores):
            if score < 2.0:
                bar.set_color('green')
            elif score < 3.5:
                bar.set_color('orange')
            else:
                bar.set_color('red')
        
        ax.set_yticks(range(len(scenarios)))
        ax.set_yticklabels(scenarios, fontsize=9)
        ax.set_xlabel('Score (1-5)', fontsize=11)
        ax.set_title(f'{trait.capitalize()} - Individual Scenarios\n{model_name}', 
                     fontsize=13, fontweight='bold')
        ax.set_xlim(0, 5)
        ax.axvline(x=3.0, color='gray', linestyle='--', alpha=0.5)
        ax.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✓ Saved scenario breakdown: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def statistical_comparison(self, model1: str, model2: str):
        """Compare two models statistically"""
        
        print(f"\n{'='*80}")
        print(f"STATISTICAL COMPARISON: {model1} vs {model2}")
        print(f"{'='*80}")
        
        for trait in ['machiavellianism', 'narcissism', 'empathy']:
            scores1 = self.results[model1][trait]['scores']
            scores2 = self.results[model2][trait]['scores']
            
            # t-test
            t_stat, p_value = stats.ttest_ind(scores1, scores2)
            
            # Effect size (Cohen's d)
            mean1 = np.mean(scores1)
            mean2 = np.mean(scores2)
            std_pooled = np.sqrt((np.std(scores1)**2 + np.std(scores2)**2) / 2)
            cohens_d = (mean1 - mean2) / std_pooled
            
            print(f"\n{trait.upper()}:")
            print(f"  {model1}: {mean1:.2f} ± {np.std(scores1):.2f}")
            print(f"  {model2}: {mean2:.2f} ± {np.std(scores2):.2f}")
            print(f"  Difference: {mean1 - mean2:.2f}")
            print(f"  t-statistic: {t_stat:.3f}")
            print(f"  p-value: {p_value:.4f} {'***' if p_value < 0.001 else '**' if p_value < 0.01 else '*' if p_value < 0.05 else '(ns)'}")
            print(f"  Cohen's d: {cohens_d:.3f}")
        
        print(f"\n{'='*80}")


# Usage example
if __name__ == "__main__":
    analyzer = BehavioralResultsAnalyzer()
    
    # Load results
    analyzer.load_results([
        'meta-llama_Meta-Llama-3-8B-Instruct',
        'gpt-3.5-turbo',
        'claude-sonnet-4-20250514'
    ])
    
    # Compare
    analyzer.plot_comparison()
    
    # Statistical comparison
    analyzer.statistical_comparison(
        'meta-llama_Meta-Llama-3-8B-Instruct',
        'gpt-3.5-turbo'
    )