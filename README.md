# Neural Replicators

Self-replicating hypernetworks emerging from primordial soup.

![Replicators demo](assets/evolution_fourier.gif)
The population moves from random weights, to weights that either replicate or flip.


![Scores](assets/scores_over_time.png)
The system rapidly produces the replicators.

## Method

Population of N matrices. Sample pairs A and B and run the following computation to get an updated A' and B', returning them to the population:

```
W'_A[idx] = f(W_B · W_A · W_embed(idx))
W'_B[idx] = f(W_A · W_B · W_embed(idx))
```

Where W_embed maps weight indices to vectors, f aggregates to scalars.

## Run

```bash
uv run python main.py
```
