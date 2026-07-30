"""
Ecological model analysis

1. Calculate the mean number of iterations until permanent extinction for each
   species in each flask as a function of the initial population size.
2. Calculate the mean number of iterations until permanent extinction for each
   species in each flask as a function of nutrient density.
"""

import eco_model_2 as eco
import numpy as np
import matplotlib.pyplot as plt

class mean_iterations_until_extinction:

    def permanent_extinction_time(history, species):
        """
        Return the first permanent extinction time of a species.

        Parameters
        ----------
        history : list
            List of occupancy tuples.

        species : int
            0 -> Chlorella
            1 -> Brachionus

        Returns
        -------
        int
            First time step after which the species is never observed again.

            Returns len(history) if the species is still alive at the final
            observation.
        """

        last_alive = -1

        for t, state in enumerate(history):
            if state[species]:
                last_alive = t

        # Species never appeared.
        if last_alive == -1:
            return 0

        # Species survived until the end of the simulation.
        if last_alive == len(history) - 1:
            return len(history)

        return last_alive + 1


    initial_states = [
        [(1, 1), (0, 0)]
    ]


class mean_extinction_against_Ni:

    """Compute and plot mean number of permanent extinctions vs. `Ni`.

    This class runs repeated stochastic simulations using `eco.sim_run` for
    multiple values of the dilution rate `delta`. For each simulation it
    counts how many of the four possible populations (Chl and Bra in Flask 1
    and Flask 2) experienced permanent extinction before the end of the
    observation window. The mean (and optional standard deviation) across
    repeated runs is returned and can be plotted.
    """

    def __init__(
        self,
        initial_state=[(1, 1), (1, 1)],
        N1_0=150,
        C1_0=50,
        R1_0=10,
        B1_0=20,
        N2_0=150,
        C2_0=50,
        R2_0=10,
        B2_0=20,
    ):
        self.initial_state = initial_state
        self.N1_0 = N1_0
        self.C1_0 = C1_0
        self.R1_0 = R1_0
        self.B1_0 = B1_0
        self.N2_0 = N2_0
        self.C2_0 = C2_0
        self.R2_0 = R2_0
        self.B2_0 = B2_0

    def _count_permanent_extinctions(self, histories):
        """Return permanent-extinction times for the four populations.

        Returns a tuple of four integers giving the first time step after which
        the population is never observed again (as `permanent_extinction_time`)
        for (Chl flask1, Bra flask1, Chl flask2, Bra flask2). If a population
        survives to the end, the returned time equals len(history).
        """
        hist1, hist2 = histories
        pet = mean_iterations_until_extinction.permanent_extinction_time
        t_chl_1 = pet(hist1, 0)
        t_bra_1 = pet(hist1, 1)
        t_chl_2 = pet(hist2, 0)
        t_bra_2 = pet(hist2, 1)
        return (t_chl_1, t_bra_1, t_chl_2, t_bra_2)

    def compute_mean_extinctions(self, Nis, n_runs=200, iter=10):
        """Compute mean and std of extinction counts for each `Ni`.

        Parameters
        ----------
        deltas : sequence
            Iterable of `delta` values to evaluate.
        n_runs : int
            Number of stochastic replicates per `delta`.
        iter : int
            Number of discrete migration/observation steps passed to `eco.sim_run`.
        (Note: `eco.sim_run` currently chooses integrator internally; no
        `use_numba` forwarding is provided here.)

        Returns
        -------
        tuple
            `(deltas_array, means, stds)` as NumPy arrays.
        """
        Nis = np.asarray(list(Nis))
        # Store per-population times: shape (len(deltas), 4)
        means = np.zeros((len(Nis), 4), dtype=float)
        stds = np.zeros((len(Nis), 4), dtype=float)

        for i, Ni in enumerate(Nis):
            print("log", i)
            times = np.zeros((n_runs, 4), dtype=float)
            for j in range(n_runs):
                print("sublog "+str(i)+"."+str(j))
                histories = eco.sim_run(
                    Ni = Ni,
                    N1_0=self.N1_0,
                    C1_0=self.C1_0,
                    R1_0=self.R1_0,
                    B1_0=self.B1_0,
                    N2_0=self.N2_0,
                    C2_0=self.C2_0,
                    R2_0=self.R2_0,
                    B2_0=self.B2_0,
                    initial_state=self.initial_state,
                    iter=iter,
                )
                times[j, :] = self._count_permanent_extinctions(histories)
            means[i, :] = np.mean(times, axis=0)
            stds[i, :] = np.std(times, axis=0, ddof=0)

        return Nis, means, stds

    def plot_mean_extinctions(self, Nis, n_runs=200, iter=10, savepath=None):
        """Compute and plot mean extinction counts vs Ni.

        Returns the `(deltas, means, stds)` tuple and shows (or saves) a plot.
        """
        Nis_arr, means, stds = self.compute_mean_extinctions(Nis, n_runs, iter)

        labels = ['Chl Flask1', 'Bra Flask1', 'Chl Flask2', 'Bra Flask2']
        plt.figure(figsize=(9, 6))
        for k in range(4):
            plt.plot(Nis_arr, means[:, k], 'o-', label=labels[k])
        plt.xlabel('Ni (flow rate)')
        plt.ylabel('Mean iterations until permanent extinction')
        plt.title('Mean time-to-permanent-extinction vs. Ni')
        plt.legend()
        plt.grid(True)
        if savepath is not None:
            # ensure filename has an image extension
            import os
            base = savepath
            if os.path.isdir(savepath):
                base = os.path.join(savepath, 'Ni_extinction_plot.png')
            elif not os.path.splitext(savepath)[1]:
                base = savepath + '.png'
            plt.savefig(base, dpi=150, bbox_inches='tight')
        plt.show()

        return Nis_arr, means, stds
    
if __name__ == "__main__":
    Nis_range = [i for i in range(51)]
    Analyzer = mean_extinction_against_Ni()
    Analyzer.plot_mean_extinctions(Nis=Nis_range, savepath='docs/Ni_extinction_plot_2'+str(Analyzer.initial_state), iter = 25)
