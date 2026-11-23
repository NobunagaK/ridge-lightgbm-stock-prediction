"""Registered search identities, budget accounting and explicit teaching reductions."""

from itertools import product

METHODS = ("C-RANK", "E-PG", "E-SPSA")
CONTROLS = ("C-FROZEN", "C-SUP")
YEARS = (2020, 2021, 2022, 2023)
DEVELOPMENT_SEEDS = (11, 29, 47)
FINAL_SEEDS = (11, 29, 47, 71, 101)
TIE_TOLERANCE = 1e-6


def configurations(method):
    if method not in METHODS:
        raise ValueError("Unknown post-training method")
    rates = (.03, .10) if method == "E-SPSA" else (.001, .003)
    return [{"method": method, "configuration": f"{method}-{index:02d}",
             "learning_rate": rate, "beta_kl": penalty}
            for index, (rate, penalty) in enumerate(product(rates, (.01, .10)), 1)]


def steps(method, *, teaching=False):
    """Teaching uses one eighth of each registered budget, never research results."""
    if type(teaching) is not bool or method not in METHODS:
        raise ValueError("Expected a method and a boolean teaching flag")
    base = (8, 16, 32, 64) if method == "E-SPSA" else (64, 128, 256, 512)
    return tuple(value // 8 for value in base) if teaching else base


def budget(method, step):
    """C-RANK's budget coordinate is matched steps, not fictitious reward calls."""
    return int(step) * (512 if method == "E-SPSA" else 64)


def posttraining_plan(*, teaching=False):
    if type(teaching) is not bool:
        raise ValueError("teaching must be a boolean")
    curves = []
    for method in METHODS:
        for configuration, year, seed in product(configurations(method), YEARS, DEVELOPMENT_SEEDS):
            curves.append({**configuration, "validation_year": year, "seed": seed,
                           "trial_id": f"{configuration['configuration']}-{year}-{seed}",
                           "checkpoints": list(steps(method, teaching=teaching)),
                           "max_steps": steps(method, teaching=teaching)[-1]})
    return {
        "schema_version": 1, "purpose": "teaching" if teaching else "research",
        "backend": "numpy_cpu_float64", "feature_group": "F3",
        "sigma": .30, "batch_size": 8, "samples": 8, "directions": 4,
        "sampling": "without_replacement_within_update; independent_between_updates",
        "signal_minimum": 40, "active_minimum": 2,
        "development_seeds": list(DEVELOPMENT_SEEDS), "final_seeds": list(FINAL_SEEDS),
        "curve_count": len(curves), "validation_nodes": len(curves) * 4,
        "ablation_count": 18, "final_stochastic_fits": 15,
        "training_reward_call_limit": 96 * budget("E-PG", steps("E-PG", teaching=teaching)[-1]),
        "ridge_development_fit_limit": 72, "ridge_final_fit_limit": 18,
        "curves": curves, "holdout_accessed": False,
    }


def ablation_plan(selected):
    """Ablations inherit winners and selected endpoints; they never add a search."""
    result = []
    for method, variant in (("E-PG", "no_kl"), ("E-SPSA", "no_kl"), ("E-PG", "no_loo")):
        winner = selected.get(method)
        for year, seed in product((2022, 2023), DEVELOPMENT_SEEDS):
            row = {"trial_id": f"{method}-{variant}-{year}-{seed}", "method": method,
                   "variant": variant, "validation_year": year, "seed": seed,
                   "status": "pending" if winner else "blocked_no_winner"}
            if winner:
                row.update(configuration=winner["configuration"],
                           learning_rate=winner["learning_rate"],
                           beta_kl=0. if variant == "no_kl" else winner["beta_kl"],
                           baseline="zero" if variant == "no_loo" else "loo",
                           max_steps=winner["step"], checkpoints=[winner["step"]])
            result.append(row)
    return result
