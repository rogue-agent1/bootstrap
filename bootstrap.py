#!/usr/bin/env python3
"""Bootstrap resampling for confidence intervals and hypothesis testing."""
import sys, random, math

def bootstrap_mean_ci(data, n_boot=10000, alpha=0.05, seed=42):
    rng = random.Random(seed); n = len(data); means = []
    for _ in range(n_boot):
        sample = [data[rng.randint(0, n-1)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(n_boot * alpha / 2)]
    hi = means[int(n_boot * (1 - alpha / 2))]
    return {"mean": sum(data)/n, "ci_low": lo, "ci_high": hi, "se": math.sqrt(sum((m - sum(data)/n)**2 for m in means) / n_boot)}

def bootstrap_diff(a, b, n_boot=10000, seed=42):
    rng = random.Random(seed); na, nb = len(a), len(b); diffs = []
    for _ in range(n_boot):
        sa = [a[rng.randint(0, na-1)] for _ in range(na)]
        sb = [b[rng.randint(0, nb-1)] for _ in range(nb)]
        diffs.append(sum(sa)/na - sum(sb)/nb)
    diffs.sort()
    return {"diff": sum(a)/na - sum(b)/nb, "ci_low": diffs[int(n_boot*0.025)], "ci_high": diffs[int(n_boot*0.975)],
            "p_value": sum(1 for d in diffs if d <= 0) / n_boot}

def permutation_test(a, b, n_perm=10000, seed=42):
    rng = random.Random(seed)
    observed = abs(sum(a)/len(a) - sum(b)/len(b))
    combined = a + b; count = 0
    for _ in range(n_perm):
        rng.shuffle(combined)
        sa = combined[:len(a)]; sb = combined[len(a):]
        if abs(sum(sa)/len(sa) - sum(sb)/len(sb)) >= observed: count += 1
    return {"observed_diff": observed, "p_value": count / n_perm}

def main():
    if len(sys.argv) < 2: print("Usage: bootstrap.py <demo|test>"); return
    if sys.argv[1] == "test":
        data = [10, 12, 11, 13, 14, 10, 12, 11, 13, 15]
        r = bootstrap_mean_ci(data)
        assert r["ci_low"] < r["mean"] < r["ci_high"]
        assert 10 < r["mean"] < 14
        assert r["se"] > 0
        # Different groups
        a = [20, 22, 21, 23, 24]; b = [10, 12, 11, 13, 14]
        rd = bootstrap_diff(a, b)
        assert rd["diff"] > 0; assert rd["ci_low"] > 0  # clearly different
        # Same group
        rd2 = bootstrap_diff([10,11,12], [10,11,12])
        assert abs(rd2["diff"]) < 1
        # Permutation test
        rp = permutation_test([20,22,21], [10,12,11])
        assert rp["p_value"] < 0.15  # should be significant
        print("All tests passed!")
    else:
        data = [23, 25, 28, 22, 27, 24, 26, 29, 21, 25]
        r = bootstrap_mean_ci(data)
        print(f"Mean: {r['mean']:.2f}, 95% CI: [{r['ci_low']:.2f}, {r['ci_high']:.2f}]")

if __name__ == "__main__": main()
