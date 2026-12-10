# How Much Smoothing Helps Treatment Policies When Every Cell Is Noisy

On synthetic data with bounded per-cell signal-to-noise, a sweep of kernel bandwidth shows how deciding cell by cell, pooling everything, and borrowing signal from neighboring cells compare as the number of covariate cells grows.

Inspired by Koch et al., Policy Learning with Weak Signals (arXiv:2610.10167). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/weak-signal-smoothing-sweep-0167/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| No-sharing rule regret, K = 100 (relative) | 0.7402 |
| Best kernel smoother regret, K = 100 (relative) | 0.2211 |
| Lowest-regret bandwidth, K = 100 (oracle, on [0, 1]) | 0.1299 |
| No-sharing rule regret, K = 400 (relative) | 0.7349 |
| Best kernel smoother regret, K = 400 (relative) | 0.0485 |
| Lowest-regret bandwidth, K = 400 (oracle, on [0, 1]) | 0.1299 |
| No-sharing rule regret, K = 1600 (relative) | 0.7332 |
| Best kernel smoother regret, K = 1600 (relative) | 0.0159 |
| Lowest-regret bandwidth, K = 1600 (oracle, on [0, 1]) | 0.0854 |
| Pool-everyone rule regret, K = 1600 (relative) | 0.8242 |
| Largest per-cell effect over noise sd (ratio) | 0.49 |
| Log-log slope of best kernel regret vs K | -0.95 |

- In this toy run, the rule that uses only each cell's own estimate had relative welfare regret of 0.740, 0.735 and 0.733 at K = 100, 400 and 1600, so more cells did not help it when the max per-cell signal-to-noise was 0.490.
- Treating everyone or no one from the pooled estimate did worse still, with regret of 0.878, 0.851 and 0.824 at the same three values of K.
- The best Gaussian kernel smoother had much lower regret, 0.221 at K = 100, 0.048 at K = 400 and 0.016 at K = 1600, with a log-log slope against K of -0.950.
- The lowest-regret bandwidth was 0.1299 at K = 100 and K = 400 and shrank to 0.0854 at K = 1600, so the best amount of sharing changed with the number of cells in this toy.
- A Monte Carlo check at K = 100 with 200 simulated datasets came out close to the exact values (no sharing 0.742 vs 0.740, kernel 0.246 with se 0.021 vs 0.221, pool 0.870 vs 0.878).

## Limits

- Everything uses synthetic data that the script generates, with one made-up smooth effect and one noise pattern. It is not the paper's data and does not test the paper's method.
- The best bandwidth is picked using the true effects, so the kernel numbers are an oracle choice inside the toy. A real rule would have to pick the bandwidth from noisy data and would likely do worse.
- The Monte Carlo check was run only at K = 100 with 200 datasets. The larger K values rely on the exact formula alone.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
