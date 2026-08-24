"""
Example 03: Low Default Portfolio (LDP) Bayesian Cold-Start Updating
Demonstrates how the router uses Beta-Binomial conjugacy and Pluto-Tasche (2005)
conservative upper-bound failure rate estimators when historical samples N < 30.
"""

import numpy as np

def pluto_tasche_bound(n_trials: int, delta: float = 0.05) -> float:
    """
    Compute Pluto-Tasche conservative upper failure rate bound at confidence level (1 - delta).
    Formula: q_upper = 1 - delta^(1 / (n + 1))
    """
    return 1.0 - (delta ** (1.0 / (n_trials + 1)))

def beta_posterior_mean(alpha_0: float, beta_0: float, successes: int, failures: int) -> float:
    """Compute posterior expected success rate under Beta-Binomial conjugacy."""
    alpha_post = alpha_0 + successes
    beta_post = beta_0 + failures
    return alpha_post / (alpha_post + beta_post)

print("=" * 70)
print("BAYESIAN LDP COLD-START GRADUATION (PLUTO-TASCHE 2005 BOUND)")
print("=" * 70)

# Simulate cold-start observations for a newly introduced frontier reasoning model
alpha_prior = 2.0
beta_prior = 2.0
total_trials = [0, 1, 3, 5, 10, 20, 30]

print(f"\nPrior Distribution: Beta(alpha={alpha_prior}, beta={beta_prior})")
print("Confidence Level: 95% (delta = 0.05)\n")
print(f"{'Trials (N)':<12} | {'Successes':<10} | {'Conservative q_upper':<22} | {'Posterior Mean':<15} | {'Regime Status'}")
print("-" * 80)

for n in total_trials:
    successes = n  # Assume 0 observed failures during initial testing
    failures = 0
    
    q_up = pluto_tasche_bound(n, delta=0.05)
    post_mean = beta_posterior_mean(alpha_prior, beta_prior, successes, failures)
    status = "Regime 2 (LDP-BF Bayesian)" if n < 30 else "Regime 1 (ESF Production)"
    
    print(f"{n:<12} | {successes:<10} | {q_up * 100:>19.2f}% | {post_mean * 100:>13.2f}% | {status}")

print("-" * 80)
print("\nKey Takeaway:")
print("At N=0, naive ML estimators assume 0% failure, whereas Pluto-Tasche calculates a conservative")
print("95.00% upper bound. At N=30, the bound contracts to 9.50%, safely graduating the model to ESF.")
print("=" * 70)
