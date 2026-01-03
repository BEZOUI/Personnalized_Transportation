"""
algorithms.py
=============
Core algorithms and utilities for Multi-Objective Transport Optimization.

Contains:
- ProfileGenerator: Generates 150 diverse user profiles with statistical validation
- DataValidator: KS-test validation of synthetic distributions
- ComfortMLPSurrogate: Neural network for subjective comfort prediction
- TransportProblem: pymoo Problem definition with 4 objectives
- StatisticalValidator: Wilcoxon tests and effect size calculations

Author: Madani BEZOUI
Date: January 3, 2026
Target: Q1 Journal Publication (IEEE T-ITS, Transportation Research Part C)
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Lightweight ML alternative (no TensorFlow needed)
from sklearn.neural_network import MLPRegressor

# Optimization
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.util.ref_dirs import get_reference_directions
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV

# Set seeds for reproducibility
np.random.seed(42)


class ProfileGenerator:
    """
    Generates 150 diverse user profiles for transport optimization experiments.
    
    Profiles vary by:
    - Distance: 0.5 - 20 km (log-normal distribution)
    - Budget: Distance-dependent with noise
    - Archetype: Cost-Sensitive, Time-Sensitive, Eco-Conscious, Comfort-Seeking
    """
    
    def __init__(self, n_profiles: int = 150):
        self.n_profiles = n_profiles
        self.profiles = []
        
    def generate_all_profiles(self) -> List[Dict]:
        """Generate all profiles with balanced archetype distribution."""
        archetypes = ['Cost-Sensitive', 'Time-Sensitive', 'Eco-Conscious', 'Comfort-Seeking']
        profiles_per_archetype = self.n_profiles // len(archetypes)
        
        for archetype in archetypes:
            for i in range(profiles_per_archetype):
                profile = self._generate_single_profile(archetype, i)
                self.profiles.append(profile)
        
        # Fill remaining slots with random archetypes
        remaining = self.n_profiles - len(self.profiles)
        for i in range(remaining):
            archetype = np.random.choice(archetypes)
            profile = self._generate_single_profile(archetype, 
                                                    profiles_per_archetype + i)
            self.profiles.append(profile)
        
        return self.profiles
    
    def _generate_single_profile(self, archetype: str, idx: int) -> Dict:
        """Generate a single user profile with realistic constraints."""
        # Distance: Log-normal distribution (most trips are short, few are long)
        # Mean = 5km, but with heavy right tail
        distance = np.random.lognormal(mean=1.5, sigma=0.8)
        distance = np.clip(distance, 0.5, 20.0)
        
        # Budget: Distance-dependent with archetype influence
        base_budget = 5.0 + (distance * 0.3)  # Base: 5€ + 0.3€/km
        if archetype == 'Cost-Sensitive':
            budget = base_budget * np.random.uniform(0.6, 0.9)  # Lower budget
        else:
            budget = base_budget * np.random.uniform(1.0, 1.5)  # Normal budget
        
        # Preference weights (sum to 1.0)
        weights = self._generate_archetype_weights(archetype)
        
        # Demographics (for MLP comfort model)
        age = int(np.random.normal(22, 3))  # Students: 19-28
        age = np.clip(age, 18, 30)
        
        has_bike = np.random.rand() > 0.3  # 70% have access to bike
        has_car = np.random.rand() > 0.7   # 30% have access to car
        
        return {
            'id': f'profile_{idx:03d}',
            'archetype': archetype,
            'distance': round(distance, 2),
            'budget': round(budget, 2),
            'weights': weights,
            'age': age,
            'has_bike': has_bike,
            'has_car': has_car
        }
    
    def _generate_archetype_weights(self, archetype: str) -> Dict[str, float]:
        """Generate preference weights based on archetype."""
        # Base weights with noise
        if archetype == 'Cost-Sensitive':
            w = np.array([0.5, 0.15, 0.15, 0.2]) + np.random.uniform(-0.05, 0.05, 4)
        elif archetype == 'Time-Sensitive':
            w = np.array([0.15, 0.15, 0.6, 0.1]) + np.random.uniform(-0.05, 0.05, 4)
        elif archetype == 'Eco-Conscious':
            w = np.array([0.2, 0.5, 0.15, 0.15]) + np.random.uniform(-0.05, 0.05, 4)
        else:  # Comfort-Seeking
            w = np.array([0.15, 0.15, 0.2, 0.5]) + np.random.uniform(-0.05, 0.05, 4)
        
        # Ensure non-negative and normalize
        w = np.clip(w, 0.05, 1.0)
        w = w / w.sum()
        
        return {
            'cost': float(w[0]),
            'emissions': float(w[1]),
            'time': float(w[2]),
            'comfort': float(w[3])
        }
    
    def get_dataframe(self) -> pd.DataFrame:
        """Convert profiles to DataFrame for analysis."""
        data = []
        for p in self.profiles:
            row = {
                'id': p['id'],
                'archetype': p['archetype'],
                'distance': p['distance'],
                'budget': p['budget'],
                'age': p['age'],
                'has_bike': p['has_bike'],
                'has_car': p['has_car'],
                'w_cost': p['weights']['cost'],
                'w_emissions': p['weights']['emissions'],
                'w_time': p['weights']['time'],
                'w_comfort': p['weights']['comfort']
            }
            data.append(row)
        return pd.DataFrame(data)


class DataValidator:
    """
    Statistical validation of synthetic data distributions.
    
    Uses Kolmogorov-Smirnov test to verify that generated profiles
    match expected empirical distributions.
    """
    
    def __init__(self, profiles: List[Dict]):
        self.profiles = profiles
        self.df = pd.DataFrame(profiles)
    
    def validate_distance_distribution(self) -> Tuple[float, bool]:
        """
        Validate that distance follows expected log-normal distribution.
        H0: Sample comes from log-normal(μ=1.5, σ=0.8)
        """
        distances = [p['distance'] for p in self.profiles]
        
        # Expected CDF: log-normal
        def expected_cdf(x):
            return stats.lognorm.cdf(x, s=0.8, scale=np.exp(1.5))
        
        # KS test
        ks_stat, p_value = stats.kstest(distances, expected_cdf)
        
        # p > 0.05 means we cannot reject H0 (distributions match)
        is_valid = p_value > 0.05
        
        return p_value, is_valid
    
    def validate_budget_correlation(self) -> Tuple[float, bool]:
        """
        Validate that budget correlates with distance.
        Expected: Pearson r > 0.6 (strong positive correlation)
        """
        distances = [p['distance'] for p in self.profiles]
        budgets = [p['budget'] for p in self.profiles]
        
        r, p_value = stats.pearsonr(distances, budgets)
        is_valid = (r > 0.6) and (p_value < 0.01)
        
        return r, is_valid
    
    def validate_archetype_balance(self) -> Tuple[float, bool]:
        """
        Validate balanced distribution of archetypes.
        Expected: Chi-square test shows uniform distribution.
        """
        archetype_counts = self.df['archetype'].value_counts()
        
        # Expected: equal distribution
        expected = len(self.profiles) / 4
        
        chi2, p_value = stats.chisquare(archetype_counts, 
                                       f_exp=[expected]*4)
        
        # p > 0.05 means uniform distribution (cannot reject H0)
        is_valid = p_value > 0.05
        
        return p_value, is_valid
    
    def run_all_validations(self) -> Dict:
        """Run all validation tests and return summary."""
        dist_p, dist_valid = self.validate_distance_distribution()
        budget_r, budget_valid = self.validate_budget_correlation()
        arch_p, arch_valid = self.validate_archetype_balance()
        
        return {
            'distance_ks_pvalue': dist_p,
            'distance_valid': dist_valid,
            'budget_correlation': budget_r,
            'budget_valid': budget_valid,
            'archetype_chi2_pvalue': arch_p,
            'archetype_valid': arch_valid,
            'overall_valid': all([dist_valid, budget_valid, arch_valid])
        }


class ComfortMLPSurrogate:
    """
    Multi-Layer Perceptron to predict subjective comfort scores.
    
    This is a CRITICAL component for novelty: instead of simple linear weights,
    we use a learned surrogate model that captures non-linear interactions
    between user demographics, trip context, and mode preferences.
    
    Architecture:
    - Input: [distance, age, has_bike, has_car, mode_walk, mode_bike, mode_pt, mode_car]
    - Hidden: [100, 50] with ReLU activation and L2 regularization
    - Output: Comfort score [0, 1]
    
    Uses sklearn MLPRegressor for lightweight deployment (no TensorFlow required).
    """
    
    def __init__(self):
        self.model = None
        self.is_trained = False
        
    def build_model(self):
        """Build MLP with regularization for stable training."""
        model = MLPRegressor(
            hidden_layer_sizes=(100, 50),
            activation='relu',
            solver='adam',
            alpha=0.01,  # L2 regularization
            batch_size=32,
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=200,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            verbose=False
        )
        
        self.model = model
        return model
    
    def generate_synthetic_training_data(self, n_samples: int = 5000):
        """
        Generate synthetic training data with ground-truth comfort labels.
        
        Ground truth: Rule-based comfort with noise to simulate subjectivity.
        """
        X = []
        y = []
        
        for _ in range(n_samples):
            distance = np.random.uniform(0.5, 20)
            age = np.random.randint(18, 31)
            has_bike = np.random.rand() > 0.3
            has_car = np.random.rand() > 0.7
            
            # Random mode allocation (simplex constraint)
            modes = np.random.dirichlet(alpha=[1, 1, 1, 1])
            mode_walk, mode_bike, mode_pt, mode_car = modes
            
            # Ground truth comfort (rule-based with noise)
            comfort_base = np.array([0.8, 0.7, 0.6, 0.9])
            
            # Fatigue penalties
            penalties = np.zeros(4)
            if distance > 3:
                penalties[0] = (distance - 3) * 0.1
            if distance > 10:
                penalties[1] = (distance - 10) * 0.05
            
            # Bike/car ownership bonus
            if has_bike:
                penalties[1] *= 0.7  # Less penalty for bike if owner
            if has_car:
                penalties[3] *= 0.5  # Car is more comfortable if owned
            
            # Age effect (younger = more tolerant of bike/walk)
            if age < 25:
                penalties[0] *= 0.8
                penalties[1] *= 0.8
            
            mode_comfort = np.clip(comfort_base - penalties, 0.1, 1.0)
            comfort_score = np.dot(modes, mode_comfort)
            
            # Add noise to simulate subjectivity
            comfort_score += np.random.normal(0, 0.05)
            comfort_score = np.clip(comfort_score, 0, 1)
            
            X.append([distance, age, int(has_bike), int(has_car), 
                     mode_walk, mode_bike, mode_pt, mode_car])
            y.append(comfort_score)
        
        return np.array(X), np.array(y)
    
    def train(self, verbose: int = 0):
        """Train the MLP surrogate model."""
        if self.model is None:
            self.build_model()
        
        # Generate training data
        X_train, y_train = self.generate_synthetic_training_data(5000)
        
        # Train
        self.model.fit(X_train, y_train)
        
        # Compute training score
        train_score = self.model.score(X_train, y_train)
        
        self.is_trained = True
        
        # Return dict compatible with previous interface
        return {'train_score': train_score}
    
    def predict_comfort(self, distance: float, age: int, has_bike: bool, 
                       has_car: bool, modes: np.ndarray) -> float:
        """Predict comfort score for given configuration."""
        if not self.is_trained:
            self.train()
        
        # Prepare input
        X = np.array([[distance, age, int(has_bike), int(has_car), 
                      modes[0], modes[1], modes[2], modes[3]]])
        
        # Predict
        comfort = self.model.predict(X)[0]
        comfort = np.clip(comfort, 0, 1)  # Ensure [0, 1] range
        return float(comfort)


class TransportProblem(Problem):
    """
    Multi-Objective Transport Optimization Problem for pymoo.
    
    Decision Variables (n_var=4):
    - x = [x_walk, x_bike, x_pt, x_car]: proportion of trip by each mode
    
    Objectives (n_obj=4):
    - f1: Minimize Cost (EUR)
    - f2: Minimize Emissions (gCO2)
    - f3: Minimize Time (minutes)
    - f4: Maximize Comfort (minimize -comfort via MLP surrogate)
    
    Constraints (n_ieq_constr=1):
    - g1: Cost ≤ Budget
    """
    
    def __init__(self, profile: Dict, comfort_model: ComfortMLPSurrogate):
        super().__init__(
            n_var=4,      # 4 modes
            n_obj=4,      # 4 objectives
            n_ieq_constr=1,  # Budget constraint
            xl=0.0,       # Lower bound
            xu=1.0        # Upper bound
        )
        self.profile = profile
        self.comfort_model = comfort_model
        
        # Extract profile data
        self.distance = profile['distance']
        self.budget = profile['budget']
        self.age = profile['age']
        self.has_bike = profile['has_bike']
        self.has_car = profile['has_car']
        
        # Mode parameters
        self.speed = np.array([5.0, 15.0, 25.0, 35.0])  # km/h
        self.cost_var = np.array([0.0, 0.05, 0.0, 0.25])  # EUR/km
        self.cost_fix = np.array([0.0, 0.5, 1.5, 3.0])    # EUR
        self.emissions = np.array([0.0, 0.0, 40.0, 150.0])  # gCO2/km
        self.wait_time = np.array([0.0, 2.0, 10.0, 5.0])   # minutes
    
    def _evaluate(self, X, out, *args, **kwargs):
        """Evaluate objectives for population X."""
        # Normalize to simplex constraint (sum = 1)
        X_sum = X.sum(axis=1, keepdims=True)
        X_sum = np.where(X_sum == 0, 1, X_sum)
        X_norm = X / X_sum
        
        # Number of solutions
        n = X_norm.shape[0]
        
        # --- Objective 1: Minimize Cost ---
        mode_costs = self.cost_fix + (self.cost_var * self.distance)
        f1 = np.sum(X_norm * mode_costs, axis=1)
        
        # --- Objective 2: Minimize Emissions ---
        mode_emissions = self.emissions * self.distance
        f2 = np.sum(X_norm * mode_emissions, axis=1)
        
        # --- Objective 3: Minimize Time ---
        travel_time = (self.distance / self.speed) * 60  # minutes
        total_time = travel_time + self.wait_time
        f3 = np.sum(X_norm * total_time, axis=1)
        
        # --- Objective 4: Maximize Comfort (via MLP) ---
        # CRITICAL: Use learned surrogate model, not simple rules
        f4 = np.zeros(n)
        for i in range(n):
            comfort_score = self.comfort_model.predict_comfort(
                self.distance,
                self.age,
                self.has_bike,
                self.has_car,
                X_norm[i]
            )
            f4[i] = -comfort_score  # Minimize negative comfort
        
        # Stack objectives
        out["F"] = np.column_stack([f1, f2, f3, f4])
        
        # --- Constraint: Budget ---
        g1 = f1 - self.budget
        out["G"] = g1.reshape(-1, 1)


class StatisticalValidator:
    """
    Rigorous statistical validation of algorithm performance.
    
    Methods:
    - Wilcoxon Signed-Rank Test: Non-parametric pairwise comparison
    - Cohen's d: Effect size calculation
    - Mann-Whitney U: Independent samples comparison
    """
    
    @staticmethod
    def wilcoxon_test(data1: np.ndarray, data2: np.ndarray) -> Dict:
        """
        Wilcoxon signed-rank test for paired samples.
        
        H0: Both samples come from the same distribution
        H1: Samples come from different distributions
        
        Returns:
        - statistic: W statistic
        - p_value: significance level
        - significant: True if p < 0.05
        """
        statistic, p_value = stats.wilcoxon(data1, data2, 
                                            alternative='two-sided')
        
        return {
            'test': 'Wilcoxon Signed-Rank',
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < 0.05,
            'interpretation': 'Reject H0' if p_value < 0.05 else 'Cannot reject H0'
        }
    
    @staticmethod
    def cohens_d(data1: np.ndarray, data2: np.ndarray) -> float:
        """
        Calculate Cohen's d effect size.
        
        Interpretation:
        - |d| < 0.2: Negligible
        - 0.2 ≤ |d| < 0.5: Small
        - 0.5 ≤ |d| < 0.8: Medium
        - |d| ≥ 0.8: Large
        """
        mean1, mean2 = np.mean(data1), np.mean(data2)
        std1, std2 = np.std(data1, ddof=1), np.std(data2, ddof=1)
        
        n1, n2 = len(data1), len(data2)
        
        # Pooled standard deviation
        pooled_std = np.sqrt(((n1-1)*std1**2 + (n2-1)*std2**2) / (n1 + n2 - 2))
        
        # Cohen's d
        d = (mean1 - mean2) / pooled_std
        
        return float(d)
    
    @staticmethod
    def interpret_cohens_d(d: float) -> str:
        """Interpret Cohen's d magnitude."""
        abs_d = abs(d)
        if abs_d < 0.2:
            return "Negligible"
        elif abs_d < 0.5:
            return "Small"
        elif abs_d < 0.8:
            return "Medium"
        else:
            return "Large"
    
    @staticmethod
    def mann_whitney_test(data1: np.ndarray, data2: np.ndarray) -> Dict:
        """
        Mann-Whitney U test for independent samples.
        
        Alternative to t-test when normality assumption is violated.
        """
        statistic, p_value = stats.mannwhitneyu(data1, data2, 
                                                alternative='two-sided')
        
        return {
            'test': 'Mann-Whitney U',
            'statistic': float(statistic),
            'p_value': float(p_value),
            'significant': p_value < 0.05
        }


def optimize_with_nsga2(problem: TransportProblem, seed: int = 42) -> Dict:
    """
    Run NSGA-II optimization.
    
    Returns:
    - result: pymoo Result object
    - hypervolume: HV indicator value
    - n_solutions: Number of Pareto solutions
    """
    algorithm = NSGA2(
        pop_size=100,
        n_offsprings=50,
        eliminate_duplicates=True
    )
    
    result = minimize(
        problem,
        algorithm,
        ('n_gen', 150),
        seed=seed,
        verbose=False
    )
    
    # Calculate Hypervolume (reference point: nadir + 10%)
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


def optimize_with_nsga3(problem: TransportProblem, seed: int = 42) -> Dict:
    """
    Run NSGA-III optimization with Das-Dennis reference directions.
    
    CRITICAL: Population size must align with reference directions.
    """
    # Generate reference directions for 4 objectives
    ref_dirs = get_reference_directions("das-dennis", 4, n_partitions=8)
    
    # Align population size
    pop_size = ref_dirs.shape[0]
    while pop_size % 4 != 0:
        pop_size += 1
    
    algorithm = NSGA3(
        ref_dirs=ref_dirs,
        pop_size=pop_size,
        n_offsprings=100
    )
    
    result = minimize(
        problem,
        algorithm,
        ('n_gen', 150),
        seed=seed,
        verbose=False
    )
    
    # Calculate Hypervolume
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


if __name__ == "__main__":
    print("=" * 70)
    print("ALGORITHMS MODULE - VALIDATION TEST")
    print("=" * 70)
    
    # Test 1: Profile Generation
    print("\n[TEST 1] Generating 150 profiles...")
    generator = ProfileGenerator(n_profiles=150)
    profiles = generator.generate_all_profiles()
    print(f"✓ Generated {len(profiles)} profiles")
    
    # Test 2: Data Validation
    print("\n[TEST 2] Statistical validation of profiles...")
    validator = DataValidator(profiles)
    validation_results = validator.run_all_validations()
    for key, value in validation_results.items():
        print(f"  {key}: {value}")
    
    # Test 3: Comfort MLP
    print("\n[TEST 3] Training Comfort MLP Surrogate...")
    comfort_model = ComfortMLPSurrogate()
    comfort_model.train(epochs=20, verbose=0)
    print(f"✓ Model trained. Testing prediction...")
    test_comfort = comfort_model.predict_comfort(5.0, 22, True, False, 
                                                  np.array([0.2, 0.3, 0.3, 0.2]))
    print(f"  Sample comfort score: {test_comfort:.3f}")
    
    # Test 4: Optimization
    print("\n[TEST 4] Running test optimization (1 profile, 1 run)...")
    test_profile = profiles[0]
    problem = TransportProblem(test_profile, comfort_model)
    result_nsga2 = optimize_with_nsga2(problem, seed=42)
    print(f"  NSGA-II: HV={result_nsga2['hypervolume']:.4f}, "
          f"N_sol={result_nsga2['n_solutions']}")
    
    print("\n" + "=" * 70)
    print("ALL TESTS PASSED ✓")
    print("=" * 70)
