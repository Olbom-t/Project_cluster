"""Finite enumeration checks the sign and scale of the model-risk correction."""

from math import factorial
from itertools import product
from common_fs import *


def main():
    rows = []
    for n in [3, 8, 16]:
        for theta in np.array([[0.25, 0.25, 0.5], [0.6, 0.25, 0.15]]):
            weights = np.array([0.2, 0.8])
            T = np.array(
                [[1, 0, 0], [0, *([weights[0]] * 2)], [0, *([weights[1]] * 2)]]
            )
            true = est = prob = 0.0
            for k in range(n + 1):
                for l in range(n - k + 1):
                    counts = np.array([k, l, n - k - l])
                    p = counts / n
                    density = factorial(n) * np.prod(
                        [v ** int(h) / factorial(int(h)) for v, h in zip(theta, counts)]
                    )
                    V = (np.diag(p) - np.outer(p, p)) / (n - 1)
                    est += density * (
                        sum(((T - np.eye(3)) @ p) ** 2)
                        + 2 * np.trace((T - np.eye(3)) @ V)
                    )
                    true += density * (
                        sum((T @ p - theta) ** 2) - sum((p - theta) ** 2)
                    )
                    prob += density
            assert abs(prob - 1) < 1e-12 and abs(est - true) < 1e-12
            rows.append(
                dict(n=n, theta=str(theta), risk=true, estimate=est, error=est - true)
            )
    write(OUTPUT / "analysis" / "exact_risk.csv", rows)


if __name__ == "__main__":
    main()
