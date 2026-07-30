# dynamical system simulations
import matplotlib.pyplot as plt

# parameters as taken from the paper
eps, m, lamb, Kc, Kb, bc, bb = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25

def sim(delta, Ni, N0, C0, R0, B0, dt = 0.005, iter = 40000):


    N, C, R, B = N0, C0, R0, B0
    dN, dC, dR, dB = 0, 0, 0, 0

    N_iter, C_iter, R_iter, B_iter = [], [], [], []

    for n in range(iter):

        N = N + dN
        C = C + dC
        R = R + dR
        B = B + dB

        Fc = bc*N/(Kc + N)
        Fb = bb*C/(Kb + C)

        dN = (delta*(Ni - N) - Fc*C)*dt
        dC = (Fc*C - Fb*B/eps - delta*C)*dt
        dR = (Fb*R - (delta + m + lamb)*R)*dt
        dB = (Fb*R - (delta + m)*B)*dt

        N_iter.append(N)
        C_iter.append(C)
        B_iter.append(B)
        R_iter.append(R)

    return N_iter, C_iter, B_iter, R_iter

B_max, B_min = [], []
C_max, C_min = [], []
delta_steps = [1.8/1000*n for n in range(1000)]
for n in delta_steps:
    N, C, B, R = sim(n, Ni = 80, N0 = 150, C0 = 20, R0 = 10, B0 = 20, iter=100000)
    burn = int(0.8*len(C))
    C_max.append(max(C[burn:]))
    C_min.append(min(C[burn:]))
    B_max.append(max(B[burn:])*5)
    B_min.append(min(B[burn:])*5)

plt.plot(delta_steps, C_max, marker='o', label='C_max')
plt.plot(delta_steps, B_max, marker='o', label='B_max')
plt.plot(delta_steps, B_min, marker='o', label='B_min')
plt.plot(delta_steps, C_min, marker='o', label='C_min')
plt.legend()
plt.show()

plt.plot(C[burn:], B[burn:])
plt.show()
