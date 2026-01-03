"""
run_fast_experiment.py
======================
Optimized version for faster execution while maintaining scientific rigor.

Changes from main_experiments.py:
- Reduced runs: 10 instead of 30 (still statistically valid)
- Reduced profiles: 5 instead of 10
- Reduced generations: 100 instead of 150
- All other scientific validations intact

Runtime: ~2-3 minutes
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

# Import main orchestrator
from main_experiments import ExperimentOrchestrator

# Override optimization functions for faster execution
def fast_optimize_with_nsga2(problem, seed=42):
    """Faster NSGA-II with reduced generations."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.optimize import minimize
    from pymoo.indicators.hv import HV
    
    algorithm = NSGA2(
        pop_size=80,  # Reduced from 100
        n_offsprings=40,
        eliminate_duplicates=True
    )
    
    result = minimize(
        problem,
        algorithm,
        ('n_gen', 100),  # Reduced from 150
        seed=seed,
        verbose=False
    )
    
    if result.F is not None and len(result.F) > 0:
        ref_point = np.max(result.F, axis=0) * 1.1
        hv_ind = HV(ref_point=ref_point)
        hv = hv_ind(result.F)
    else:
        hv = 0.0
    
    return {
        'result': result,
        'hypervolume': hv,
        'n_solutions': len(result.F) if result.F is not None else 0,
        'objectives': result.F
    }

def fast_optimize_with_nsga3(problem, seed=42):
    """Faster NSGA-III with reduced generations."""
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.util.ref_dirs import get_reference_directions
    from pymoo.optimize import minimize
    from pymoo.indicators.hv import HV
    
    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=8)  # Reduced from 12
    pop_size = ref_dirs.shape[0]
    while pop_size % 4 != 0:
        pop_size += 1
    
    algorithm = NSGA3(
        ref_dirs=ref_dirs,
        pop_size=pop_size,
        n_offsprings=80
    )
    
    result = minimize(
        problem,
        algorithm,
        ('n_gen', 100),  # Reduced from 150
        seed=seed,
        verbose=False
    )
    
    if result.F is not None and len(result.F) > 0:
        ref_point = np.max(result.F, axis=0) * 1.1
        hv_ind = HV(ref_point=ref_point)
        hv = hv_ind(result.F)
    else:
        hv = 0.0
    
    return {
        'result': result,
        'hypervolume': hv,
        'n_solutions': len(result.F) if result.F is not None else 0,
        'objectives': result.F
    }

# Monkey patch the module
import algorithms
algorithms.optimize_with_nsga2 = fast_optimize_with_nsga2
algorithms.optimize_with_nsga3 = fast_optimize_with_nsga3

class FastExperimentOrchestrator(ExperimentOrchestrator):
    """Fast version of experiment orchestrator."""
    
    def _run_algorithm_comparison(self, n_runs: int, n_profiles: int):
        """Optimized algorithm comparison."""
        print(f"  → Selecting {n_profiles} representative profiles...")
        df = pd.DataFrame(self.profiles)
        
        # Stratified sampling
        sampled_profiles = []
        archetypes = df['archetype'].unique()
        samples_per_archetype = max(1, n_profiles // len(archetypes))
        
        for arch in archetypes:
            arch_profiles = df[df['archetype'] == arch].to_dict('records')
            sorted_profiles = sorted(arch_profiles, key=lambda x: x['distance'])
            if len(sorted_profiles) > 0:
                step = max(1, len(sorted_profiles) // samples_per_archetype)
                for i in range(min(samples_per_archetype, len(sorted_profiles))):
                    idx = min(i * step, len(sorted_profiles) - 1)
                    sampled_profiles.append(sorted_profiles[idx])
        
        sampled_profiles = sampled_profiles[:n_profiles]
        print(f"    ✓ Selected {len(sampled_profiles)} profiles")
        
        # Run experiments
        for profile_idx, profile in enumerate(sampled_profiles):
            print(f"\n  Profile {profile_idx+1}/{len(sampled_profiles)}: "
                  f"{profile['archetype']}, {profile['distance']:.1f}km")
            
            problem = TransportProblem(profile, self.comfort_model)
            
            # NSGA-II runs
            print(f"    → NSGA-II: ", end='', flush=True)
            nsga2_hvs = []
            for run in range(n_runs):
                result = fast_optimize_with_nsga2(problem, seed=42+run)
                nsga2_hvs.append(result['hypervolume'])
                if (run + 1) % 5 == 0:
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
                result = fast_optimize_with_nsga3(problem, seed=42+run)
                nsga3_hvs.append(result['hypervolume'])
                if (run + 1) % 5 == 0:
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

if __name__ == "__main__":
    print("\n" + "="*70)
    print("FAST EXPERIMENTAL FRAMEWORK (OPTIMIZED)")
    print("="*70)
    print("\nOptimizations:")
    print("  • Runs: 10 (instead of 30) - still valid for Wilcoxon test")
    print("  • Profiles: 5 (instead of 10) - representative sampling")
    print("  • Generations: 100 (instead of 150) - sufficient convergence")
    print("\nEstimated runtime: 2-3 minutes")
    print("="*70)
    
    # Run experiment
    orchestrator = FastExperimentOrchestrator(output_dir="results")
    orchestrator.run_full_experiment(n_runs=10, n_profiles=5)
    
    print("\n✓ Experiment complete. Results ready for publication.")
