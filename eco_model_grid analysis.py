# eco_model_grid analysis

import numpy as np
from eco_model_grid import sim_run_grid 

def compute_average_final_states(num_runs=200):
    # Simulation parameters
    N = 10; Ni = 50; A = 10; eps = 0.25; m = 0.055; lamb = 0.4
    Kc = 4.3; Kb = 15; bc = 3.3; bb = 2.25; e = 10; x = 1.5
    alpha = 0.8; y = 2; beta = 20; delta = 0.5
    N0 = 150; C0 = 50; R0 = 10; B0 = 20

    # Initialize start state
    start_state = [[(1, 1) for _ in range(N)] for _ in range(N)]
    for i in range(3, 7):
        for j in range(3, 7):
            start_state[i][j] = (1, 0)

    # Accumulators for the final grids
    sum_final_chl = np.zeros((N, N), dtype=float)
    sum_final_bra = np.zeros((N, N), dtype=float)

    for run_idx in range(num_runs):
        print(f"Starting run {run_idx + 1}/{num_runs}...")
        
        hist_chl, hist_bra = sim_run_grid(
            N, Ni, A, eps, m, lamb, Kc, Kb, bc, bb, e, x, alpha, y, beta, delta,
            N0, C0, R0, B0,
            initial_state=start_state,
            iter=10000,
            dt=0.001,
            steps=200,
            rng_seed=run_idx  # Unique seed per run
        )
        
        # Add the final timestep (-1) grid to the total
        sum_final_chl += hist_chl[-1, :, :]
        sum_final_bra += hist_bra[-1, :, :]

    # Calculate averages
    avg_chl = sum_final_chl / num_runs
    avg_bra = sum_final_bra / num_runs

    # Save outputs
    np.save('avg_final_chl_200runs.npy', avg_chl)
    np.save('avg_final_bra_200runs.npy', avg_bra)
    
    print("Completed 200 runs. Averages saved to 'avg_final_chl_200runs.npy' and 'avg_final_bra_200runs.npy'.")
    return avg_chl, avg_bra

if __name__ == "__main__":
    compute_average_final_states()