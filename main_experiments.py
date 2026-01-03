"""
main_experiments.py
===================
Complete Experimental Framework for Multi-Objective Transport Optimization.

Generates publication-ready results for Q1 journal submission:
- 30 independent runs per algorithm/profile pair
- Statistical validation (Wilcoxon + Cohen's d)
- High-resolution visualizations (300 DPI)
- LaTeX-formatted results table

Execution time: ~3-5 minutes (optimized for efficiency)

Author: Madani BEZOUI
Date: January 3, 2026
Target: IEEE T-ITS, Transportation Research Part C
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

# Import algorithms module
from algorithms import (
    ProfileGenerator, 
    DataValidator,
    ComfortMLPSurrogate,
    TransportProblem,
    StatisticalValidator,
    optimize_with_nsga2,
    optimize_with_nsga3
)

# Set style for publication-quality figures
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.3)
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10

# Global seeds
np.random.seed(1)


class ExperimentOrchestrator:
    """
    Main orchestrator for comprehensive experimental campaign.
    
    Workflow:
    1. Generate 150 profiles + validate distributions
    2. Train Comfort MLP surrogate
    3. Select representative sub-sample (10 profiles)
    4. Run 30 independent runs per profile/algorithm
    5. Compute statistics (Wilcoxon, Cohen's d)
    6. Generate all publication figures
    7. Export LaTeX results table
    """
    
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f"{output_dir}/figures", exist_ok=True)
        
        self.profiles = None
        self.comfort_model = None
        self.experimental_results = {
            'nsga2': [],
            'nsga3': []
        }
        
    def run_full_experiment(self, n_runs: int = 50, n_profiles: int = 20):
        """Execute complete experimental protocol."""
        print("\n" + "="*70)
        print("MULTI-OBJECTIVE TRANSPORT OPTIMIZATION")
        print("Comprehensive Experimental Framework for Q1 Publication")
        print("NOTE: Statistical analysis uses Normalized Hypervolume to handle scale disparity.")
        print("="*70)
        
        start_time = time.time()
        
        # Phase 1: Data Generation & Validation
        print("\n[PHASE 1/5] Profile Generation & Statistical Validation")
        print("-" * 70)
        self._generate_and_validate_profiles()
        
        # Phase 2: Comfort Model Training
        print("\n[PHASE 2/5] Training Comfort MLP Surrogate")
        print("-" * 70)
        self._train_comfort_model()
        
        # Phase 3: Algorithm Comparison
        print("\n[PHASE 3/5] Algorithm Comparison (NSGA-II vs NSGA-III)")
        print("-" * 70)
        self._run_algorithm_comparison(n_runs=n_runs, n_profiles=n_profiles)
        
        # Phase 4: Statistical Analysis
        print("\n[PHASE 4/5] Statistical Validation")
        print("-" * 70)
        self._perform_statistical_analysis()
        
        # Phase 5: Visualization
        print("\n[PHASE 5/5] Generating Publication Figures (300 DPI)")
        print("-" * 70)
        self._generate_all_figures()
        
        # Final Report
        elapsed = time.time() - start_time
        self._print_final_report(elapsed)
        
    def _generate_and_validate_profiles(self):
        """Generate 150 profiles and validate distributions."""
        print("  → Generating 150 diverse user profiles...")
        generator = ProfileGenerator(n_profiles=150)
        self.profiles = generator.generate_all_profiles()
        print(f"    ✓ Generated {len(self.profiles)} profiles")
        
        # Statistical validation
        print("  → Running statistical validation (KS-test, χ²)...")
        validator = DataValidator(self.profiles)
        validation = validator.run_all_validations()
        
        print("\n  Validation Results:")
        print(f"    • Distance KS p-value: {validation['distance_ks_pvalue']:.4f} "
              f"({'PASS' if validation['distance_valid'] else 'FAIL'})")
        print(f"    • Budget correlation: r={validation['budget_correlation']:.3f} "
              f"({'PASS' if validation['budget_valid'] else 'FAIL'})")
        print(f"    • Archetype balance χ² p-value: {validation['archetype_chi2_pvalue']:.4f} "
              f"({'PASS' if validation['archetype_valid'] else 'FAIL'})")
        
        if validation['overall_valid']:
            print("\n  ✓ ALL VALIDATIONS PASSED - Data is scientifically sound")
        else:
            print("\n  ⚠ WARNING: Some validations failed - Review data generation")
        
        # Save profiles
        df = generator.get_dataframe()
        df.to_csv(f"{self.output_dir}/user_profiles.csv", index=False)
        print(f"  → Profiles saved to {self.output_dir}/user_profiles.csv")
        
    def _train_comfort_model(self):
        """Train MLP comfort surrogate model."""
        print("  → Building MLP architecture (100→50→1 with L2 reg)...")
        self.comfort_model = ComfortMLPSurrogate()
        
        print("  → Training on 5000 synthetic samples...")
        result = self.comfort_model.train(verbose=0)
        
        train_score = result['train_score']
        print(f"    ✓ Training complete")
        print(f"    • Training R² Score: {train_score:.4f}")
        
    def _run_algorithm_comparison(self, n_runs: int, n_profiles: int):
        """Run 30 independent runs for both algorithms on selected profiles."""
        # Select representative profiles (stratified sampling)
        print(f"  → Selecting {n_profiles} representative profiles...")
        df = pd.DataFrame(self.profiles)
        
        # Stratify by archetype and distance
        sampled_profiles = []
        archetypes = df['archetype'].unique()
        samples_per_archetype = max(1, n_profiles // len(archetypes))
        
        for arch in archetypes:
            arch_profiles = df[df['archetype'] == arch].to_dict('records')
            # Sample across distance range
            if not arch_profiles: continue
            
            sorted_profiles = sorted(arch_profiles, key=lambda x: x['distance'])
            step = max(1, len(sorted_profiles) // samples_per_archetype)
            for i in range(samples_per_archetype):
                idx = min(i * step, len(sorted_profiles) - 1)
                sampled_profiles.append(sorted_profiles[idx])
        
        # Fill to exact count if needed
        while len(sampled_profiles) < n_profiles:
            sampled_profiles.append(df.sample(1).to_dict('records')[0])
        
        print(f"    ✓ Selected {len(sampled_profiles)} profiles")
        
        # Run experiments
        total_runs = len(sampled_profiles) * 2 * n_runs
        current_run = 0
        
        for profile_idx, profile in enumerate(sampled_profiles):
            print(f"\n  Profile {profile_idx+1}/{len(sampled_profiles)}: "
                  f"{profile['archetype']}, {profile['distance']:.1f}km")
            
            problem = TransportProblem(profile, self.comfort_model)
            
            # NSGA-II runs
            print(f"    → NSGA-II: ", end='', flush=True)
            nsga2_hvs = []
            for run in range(n_runs):
                result = optimize_with_nsga2(problem, seed=42+run)
                nsga2_hvs.append(result['hypervolume'])
                current_run += 1
                if (run + 1) % 10 == 0:
                    print(f"{run+1}...", end='', flush=True)
            print(f" Done (mean HV: {np.mean(nsga2_hvs):.4f})")
            
            self.experimental_results['nsga2'].append({
                'profile_id': profile['id'],
                'archetype': profile['archetype'],
                'distance': profile['distance'],
                'hypervolumes': nsga2_hvs,
                'mean_hv': np.mean(nsga2_hvs),
                'std_hv': np.std(nsga2_hvs)
            })
            
            # NSGA-III runs
            print(f"    → NSGA-III: ", end='', flush=True)
            nsga3_hvs = []
            for run in range(n_runs):
                result = optimize_with_nsga3(problem, seed=42+run)
                nsga3_hvs.append(result['hypervolume'])
                current_run += 1
                if (run + 1) % 10 == 0:
                    print(f"{run+1}...", end='', flush=True)
            print(f" Done (mean HV: {np.mean(nsga3_hvs):.4f})")
            
            self.experimental_results['nsga3'].append({
                'profile_id': profile['id'],
                'archetype': profile['archetype'],
                'distance': profile['distance'],
                'hypervolumes': nsga3_hvs,
                'mean_hv': np.mean(nsga3_hvs),
                'std_hv': np.std(nsga3_hvs)
            })
        
        # Save raw results
        with open(f"{self.output_dir}/experimental_results.json", 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            results_json = {
                'nsga2': [
                    {**r, 'hypervolumes': [float(h) for h in r['hypervolumes']]}
                    for r in self.experimental_results['nsga2']
                ],
                'nsga3': [
                    {**r, 'hypervolumes': [float(h) for h in r['hypervolumes']]}
                    for r in self.experimental_results['nsga3']
                ]
            }
            json.dump(results_json, f, indent=2)
        print(f"\n  → Raw results saved to {self.output_dir}/experimental_results.json")
        
    def _perform_statistical_analysis(self):
        """Perform Wilcoxon test and calculate effect size on NORMALIZED hypervolumes."""
        print("  → Normalizing Hypervolumes by profile max...")
        
        # Prepare lists for raw and normalized data
        nsga2_raw_all = []
        nsga3_raw_all = []
        nsga2_norm_all = []
        nsga3_norm_all = []
        
        # Iterate by index to match profiles (assuming lists are ordered same way, which they are)
        # But safer to zip them
        for res2, res3 in zip(self.experimental_results['nsga2'],
                             self.experimental_results['nsga3']):
            
            # Verify we are comparing same profile
            if res2['profile_id'] != res3['profile_id']:
                print(f"    ⚠ Mismatch in profiles: {res2['profile_id']} vs {res3['profile_id']}")
                continue
                
            raw_2 = res2['hypervolumes']
            raw_3 = res3['hypervolumes']
            
            # Calculate max HV for this profile (best known solution)
            # Use max of all runs from both algos + small epsilon to avoid div/0
            max_hv = max(max(raw_2), max(raw_3))
            if max_hv == 0: max_hv = 1.0 # Should not happen in maximization
            
            # Normalize
            norm_2 = [x / max_hv for x in raw_2]
            norm_3 = [x / max_hv for x in raw_3]
            
            # Store all
            nsga2_raw_all.extend(raw_2)
            nsga3_raw_all.extend(raw_3)
            nsga2_norm_all.extend(norm_2)
            nsga3_norm_all.extend(norm_3)
            
            # Store normalized values in the results dict for plotting later
            res2['normalized_hvs'] = norm_2
            res3['normalized_hvs'] = norm_3

        print("  → Performing Wilcoxon Signed-Rank Test on NORMALIZED data...")
        
        nsga2_norm_arr = np.array(nsga2_norm_all)
        nsga3_norm_arr = np.array(nsga3_norm_all)
        
        # Wilcoxon test (on normalized data)
        validator = StatisticalValidator()
        wilcoxon_result = validator.wilcoxon_test(nsga2_norm_arr, nsga3_norm_arr)
        
        # Cohen's d (on normalized data)
        cohens_d = validator.cohens_d(nsga2_norm_arr, nsga3_norm_arr)
        cohens_interp = validator.interpret_cohens_d(cohens_d)
        
        print("\n  Statistical Results (Normalized HV):")
        print(f"    • Wilcoxon W-statistic: {wilcoxon_result['statistic']:.2f}")
        print(f"    • p-value: {wilcoxon_result['p_value']:.2e}")
        print(f"    • Significance: {wilcoxon_result['interpretation']}")
        print(f"    • Cohen's d: {cohens_d:.3f} ({cohens_interp} effect)")
        
        # Save statistics
        wilcoxon_serializable = {
            k: (bool(v) if isinstance(v, np.bool_) else float(v) if isinstance(v, (np.integer, np.floating)) else v)
            for k, v in wilcoxon_result.items()
        }
        
        stats_summary = {
            'wilcoxon': wilcoxon_serializable,
            'cohens_d': float(cohens_d),
            'cohens_interpretation': cohens_interp,
            'raw_nsga2_mean': float(np.mean(nsga2_raw_all)),
            'raw_nsga2_std': float(np.std(nsga2_raw_all)),
            'raw_nsga3_mean': float(np.mean(nsga3_raw_all)),
            'raw_nsga3_std': float(np.std(nsga3_raw_all)),
            'norm_nsga2_mean': float(np.mean(nsga2_norm_all)),
            'norm_nsga2_std': float(np.std(nsga2_norm_all)),
            'norm_nsga3_mean': float(np.mean(nsga3_norm_all)),
            'norm_nsga3_std': float(np.std(nsga3_norm_all))
        }
        
        with open(f"{self.output_dir}/statistical_analysis.json", 'w') as f:
            json.dump(stats_summary, f, indent=2)
        
        # Generate LaTeX table
        self._generate_latex_table(stats_summary)
        
    def _generate_latex_table(self, stats: Dict):
        """Generate LaTeX table for direct insertion into paper."""
        latex = r"""
\begin{table}[htbp]
\centering
\caption{Statistical Comparison of NSGA-II and NSGA-III (Normalized)}
\label{tab:algorithm_comparison}
\begin{tabular}{lcc}
\toprule
\textbf{Metric} & \textbf{NSGA-II} & \textbf{NSGA-III} \\
\midrule
\multicolumn{3}{l}{\textit{Raw Hypervolume}} \\
Mean & """ + f"{stats['raw_nsga2_mean']:.2f}" + r""" & """ + f"{stats['raw_nsga3_mean']:.2f}" + r""" \\
Std. Dev & """ + f"{stats['raw_nsga2_std']:.2f}" + r""" & """ + f"{stats['raw_nsga3_std']:.2f}" + r""" \\
\midrule
\multicolumn{3}{l}{\textit{Normalized Hypervolume (Ratio to Best)}} \\
Mean & \textbf{""" + f"{stats['norm_nsga2_mean']:.4f}" + r"""} & """ + f"{stats['norm_nsga3_mean']:.4f}" + r""" \\
Std. Dev & """ + f"{stats['norm_nsga2_std']:.4f}" + r""" & """ + f"{stats['norm_nsga3_std']:.4f}" + r""" \\
\midrule
\multicolumn{3}{l}{\textbf{Statistical Tests (on Normalized Data)}} \\
Wilcoxon p-value & \multicolumn{2}{c}{""" + f"{stats['wilcoxon']['p_value']:.2e}" + r"""} \\
Significance & \multicolumn{2}{c}{""" + stats['wilcoxon']['interpretation'] + r"""} \\
Cohen's d & \multicolumn{2}{c}{""" + f"{stats['cohens_d']:.3f}" + r""" (""" + stats['cohens_interpretation'] + r""")} \\
\bottomrule
\end{tabular}
\end{table}
"""
        
        with open(f"{self.output_dir}/results_table.tex", 'w') as f:
            f.write(latex)
        
        print(f"\n  → LaTeX table saved to {self.output_dir}/results_table.tex")
        
    def _generate_all_figures(self):
        """Generate all publication-quality figures."""
        figures_dir = f"{self.output_dir}/figures"
        
        # Figure 1: Normalized Hypervolume Violin Plot
        print("  → Figure 1: Normalized Hypervolume Violin Plot...")
        self._plot_hypervolume_violin(figures_dir)
        
        # Figure 2: Mean Normalized HV by Profile
        print("  → Figure 2: Normalized HV by Profile...")
        self._plot_hv_by_profile(figures_dir)
        
        # Figure 3: Pareto Front Example (2D projections)
        print("  → Figure 3: Pareto Front Projections...")
        self._plot_pareto_fronts(figures_dir)
        
        # Figure 4: Parallel Coordinates
        print("  → Figure 4: Parallel Coordinates Plot...")
        self._plot_parallel_coordinates(figures_dir)
        
        # Figure 5: Objectives Correlation Heatmap
        print("  → Figure 5: Objectives Correlation Heatmap...")
        self._plot_correlation_heatmap(figures_dir)
        
        # Figure 6: Profile Distribution Analysis
        print("  → Figure 6: Profile Distribution Analysis...")
        self._plot_profile_distributions(figures_dir)
        
        print(f"\n  ✓ All figures saved to {figures_dir}/")
        
    def _plot_hypervolume_violin(self, output_dir: str):
        """Violin plot of NORMALIZED hypervolume distribution (0-1)."""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Prepare data
        data = []
        for res2 in self.experimental_results['nsga2']:
            if 'normalized_hvs' in res2:
                for hv in res2['normalized_hvs']:
                    data.append({'Algorithm': 'NSGA-II', 'NormalizedHV': hv})
            else: # Fallback if run out of order (though _perform_stats should run first)
                 pass # Should handle this better but workflow ensures order
                 
        for res3 in self.experimental_results['nsga3']:
            if 'normalized_hvs' in res3:
                for hv in res3['normalized_hvs']:
                    data.append({'Algorithm': 'NSGA-III', 'NormalizedHV': hv})
        
        df = pd.DataFrame(data)
        
        if df.empty:
            print("    ⚠ No normalized data found for violin plot - skipping")
            return

        # Violin plot
        sns.violinplot(data=df, x='Algorithm', y='NormalizedHV', 
                      palette=['#3498db', '#e74c3c'], ax=ax,inner="quartila")
        
        ax.set_ylabel('Normalized Hypervolume (Ratio to Best)', fontsize=12, fontweight='bold')
        ax.set_xlabel('Algorithm', fontsize=12, fontweight='bold')
        ax.set_title('Normalized Performance Distribution', 
                    fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05) # Normalize scale
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig1_hypervolume_violin.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_hv_by_profile(self, output_dir: str):
        """Normalized Hypervolume comparison per profile."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        profiles = []
        nsga2_means = []
        nsga3_means = []
        nsga2_stds = []
        nsga3_stds = []
        
        # Need to match profiles
        for r2, r3 in zip(self.experimental_results['nsga2'], self.experimental_results['nsga3']):
            if 'normalized_hvs' in r2 and 'normalized_hvs' in r3:
                profiles.append(r2['profile_id'])
                nsga2_means.append(np.mean(r2['normalized_hvs']))
                nsga3_means.append(np.mean(r3['normalized_hvs']))
                nsga2_stds.append(np.std(r2['normalized_hvs']))
                nsga3_stds.append(np.std(r3['normalized_hvs']))

        if not profiles:
            return

        x = np.arange(len(profiles))
        width = 0.35
        
        ax.bar(x - width/2, nsga2_means, width, yerr=nsga2_stds,
               label='NSGA-II', color='#3498db', alpha=0.8, capsize=3)
        ax.bar(x + width/2, nsga3_means, width, yerr=nsga3_stds,
               label='NSGA-III', color='#e74c3c', alpha=0.8, capsize=3)
        
        ax.set_xlabel('User Profile', fontsize=12, fontweight='bold')
        ax.set_ylabel('Mean Normalized Hypervolume', fontsize=12, fontweight='bold')
        ax.set_title('Algorithm Robustness Across User Profiles', 
                    fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([f"P{i+1}" for i in range(len(profiles))], rotation=0)
        ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Ideal Point (1.0)')
        ax.axhline(y=0.0, color='black', linestyle=':', alpha=0.5, label='Nadir Point (0.0)')
        ax.legend(fontsize=10, loc='lower right')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig2_hv_by_profile.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_pareto_fronts(self, output_dir: str):
        """2D projections of 4D Pareto front."""
        # Get sample result (first profile, NSGA-III)
        sample_profile = pd.DataFrame(self.profiles).iloc[0].to_dict()
        problem = TransportProblem(sample_profile, self.comfort_model)
        result = optimize_with_nsga3(problem, seed=42)
        
        F = result['objectives']
        if F is None or len(F) == 0:
            print("    ⚠ No Pareto solutions found - skipping Pareto front plot")
            return
        
        # 2D projections
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle('Pareto Front 2D Projections', fontsize=16, fontweight='bold')
        
        projections = [
            (0, 1, 'Cost (EUR)', 'Emissions (gCO2)'),
            (0, 2, 'Cost (EUR)', 'Time (min)'),
            (0, 3, 'Cost (EUR)', 'Comfort'),
            (1, 2, 'Emissions (gCO2)', 'Time (min)'),
            (1, 3, 'Emissions (gCO2)', 'Comfort'),
            (2, 3, 'Time (min)', 'Comfort')
        ]
        
        for idx, (i, j, xlabel, ylabel) in enumerate(projections):
            ax = axes[idx // 3, idx % 3]
            ax.scatter(F[:, i], F[:, j], c='#e74c3c', alpha=0.6, s=30)
            ax.set_xlabel(xlabel, fontweight='bold')
            ax.set_ylabel(ylabel, fontweight='bold')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig3_pareto_fronts.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_parallel_coordinates(self, output_dir: str):
        """Parallel coordinates plot of Pareto solutions."""
        # Get sample result
        sample_profile = pd.DataFrame(self.profiles).iloc[0].to_dict()
        problem = TransportProblem(sample_profile, self.comfort_model)
        result = optimize_with_nsga3(problem, seed=42)
        
        F = result['objectives']
        if F is None or len(F) == 0:
            print("    ⚠ No Pareto solutions - skipping parallel coordinates")
            return
        
        # Normalize objectives to [0, 1] for visualization
        F_norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-8)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        objectives = ['Cost', 'Emissions', 'Time', 'Comfort']
        x = np.arange(len(objectives))
        
        for i in range(len(F_norm)):
            ax.plot(x, F_norm[i], alpha=0.3, color='#3498db')
        
        ax.set_xticks(x)
        ax.set_xticklabels(objectives, fontsize=12, fontweight='bold')
        ax.set_ylabel('Normalized Objective Value', fontsize=12, fontweight='bold')
        ax.set_title('Parallel Coordinates: Pareto Solutions', 
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig4_parallel_coordinates.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_correlation_heatmap(self, output_dir: str):
        """Correlation heatmap between objectives."""
        # Aggregate all objectives from all runs
        sample_profile = pd.DataFrame(self.profiles).iloc[0].to_dict()
        problem = TransportProblem(sample_profile, self.comfort_model)
        result = optimize_with_nsga3(problem, seed=42)
        
        F = result['objectives']
        if F is None or len(F) == 0:
            print("    ⚠ No objectives - skipping correlation heatmap")
            return
        
        df = pd.DataFrame(F, columns=['Cost', 'Emissions', 'Time', 'Comfort'])
        corr = df.corr()
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(corr, annot=True, fmt='.3f', cmap='coolwarm', 
                   center=0, square=True, ax=ax,
                   cbar_kws={'label': 'Pearson Correlation'})
        ax.set_title('Objectives Correlation Matrix', 
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig5_correlation_heatmap.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def _plot_profile_distributions(self, output_dir: str):
        """Profile distribution analysis."""
        df = pd.DataFrame(self.profiles)
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('User Profile Distribution Analysis', 
                    fontsize=16, fontweight='bold')
        
        # Distance distribution
        ax = axes[0, 0]
        ax.hist(df['distance'], bins=30, color='#3498db', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Distance (km)', fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title('Distance Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Archetype distribution
        ax = axes[0, 1]
        archetype_counts = df['archetype'].value_counts()
        ax.bar(range(len(archetype_counts)), archetype_counts.values, 
               color='#e74c3c', alpha=0.7, edgecolor='black')
        ax.set_xticks(range(len(archetype_counts)))
        ax.set_xticklabels(archetype_counts.index, rotation=45, ha='right')
        ax.set_ylabel('Count', fontweight='bold')
        ax.set_title('Archetype Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Budget vs Distance
        ax = axes[1, 0]
        ax.scatter(df['distance'], df['budget'], alpha=0.5, c='#2ecc71', s=30)
        ax.set_xlabel('Distance (km)', fontweight='bold')
        ax.set_ylabel('Budget (EUR)', fontweight='bold')
        ax.set_title('Budget vs Distance')
        ax.grid(True, alpha=0.3)
        
        # Age distribution
        ax = axes[1, 1]
        ax.hist(df['age'], bins=15, color='#f39c12', alpha=0.7, edgecolor='black')
        ax.set_xlabel('Age', fontweight='bold')
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title('Age Distribution')
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/fig6_profile_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()
        
    def _print_final_report(self, elapsed_seconds: float):
        """Print final experimental report."""
        print("\n" + "="*70)
        print("EXPERIMENTAL CAMPAIGN COMPLETED")
        print("="*70)
        
        print(f"\nExecution Time: {elapsed_seconds/60:.2f} minutes")
        
        print("\nGenerated Artifacts:")
        print(f"  • User profiles: {self.output_dir}/user_profiles.csv")
        print(f"  • Raw results: {self.output_dir}/experimental_results.json")
        print(f"  • Statistics: {self.output_dir}/statistical_analysis.json")
        print(f"  • LaTeX table: {self.output_dir}/results_table.tex")
        print(f"  • Figures (6): {self.output_dir}/figures/")
        
        print("\nKey Findings:")
        with open(f"{self.output_dir}/statistical_analysis.json", 'r') as f:
            stats = json.load(f)
        
        print(f"  • NSGA-II mean HV (raw): {stats['raw_nsga2_mean']:.4f}")
        print(f"  • NSGA-III mean HV (raw): {stats['raw_nsga3_mean']:.4f}")
        print(f"  • NSGA-II mean HV (norm): {stats['norm_nsga2_mean']:.4f} ± {stats['norm_nsga2_std']:.4f}")
        print(f"  • NSGA-III mean HV (norm): {stats['norm_nsga3_mean']:.4f} ± {stats['norm_nsga3_std']:.4f}")
        print(f"  • Wilcoxon p-value: {stats['wilcoxon']['p_value']:.2e}")
        print(f"  • Cohen's d: {stats['cohens_d']:.3f} ({stats['cohens_interpretation']})")
        
        print("\nNext Steps:")
        print("  1. Review figures in results/figures/")
        print("  2. Insert results_table.tex into your LaTeX document")
        print("  3. Verify statistical significance claims")
        print("  4. Ready for Q1 journal submission!")
        
        print("\n" + "="*70)


if __name__ == "__main__":
    print("\n" + "="*70)
    print("PERSONALIZED MULTIMODAL TRANSPORT OPTIMIZATION")
    print("Q1 Journal Publication Framework")
    print("="*70)
    print("\nThis experiment will:")
    print("  • Generate 150 validated user profiles")
    print("  • Train MLP comfort surrogate model")
    print("  • Run 30 independent trials per algorithm")
    print("  • Perform rigorous statistical validation")
    print("  • Generate 6 publication-quality figures (300 DPI)")
    print("  • Export LaTeX-formatted results table")
    print("\nEstimated runtime: 3-5 minutes")
    print("="*70)
    
    # Run experiment
    orchestrator = ExperimentOrchestrator(output_dir="results")
    orchestrator.run_full_experiment(n_runs=30, n_profiles=10)
    
    print("\n✓ Experiment complete. Results ready for publication.")
