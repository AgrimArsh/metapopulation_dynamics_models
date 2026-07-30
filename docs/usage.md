Usage
-----

Import the module and run a short two-flask simulation:

```python
from eco_model_2 import sim_run

# initial conditions (N, C, R, B) for flask1 and flask2
N1_0, C1_0, R1_0, B1_0 = 100, 1.0, 0.5, 0.2
N2_0, C2_0, R2_0, B2_0 = 100, 1.0, 0.5, 0.2

# presence/absence tuples: (chorella_present, brachionus_present)
initial_state = [(1, 1), (1, 1)]

history = sim_run(
    N1_0, C1_0, R1_0, B1_0,
    N2_0, C2_0, R2_0, B2_0,
    initial_state,
    iter=20,
)

print(history)
```

Key parameters
--------------

- `dt` (in `sim`): Euler integration time step (default `0.01`).
- `iter` (in `sim`): number of integration steps for the continuous submodel.
- `iter` (in `sim_run`): number of discrete migration/observation steps.
- `Ni`, `delta`: nutrient supply parameters used by `sim`.

Notes
-----

- The module relies on a few global parameters (e.g. `eps`, `m`, `lamb`,
  `Kc`, `Kb`, `bc`, `bb`) which are currently set near the top of the file.
- The simulation is stochastic — repeat runs will produce different
  colonization/extinction histories unless you fix the random seed.
