import matplotlib.pyplot as plt
'''
Parameters: a1, a2, b1, b2, e1, e2, m1, m2, r1, r2, v1, K, g, D

Variants: p1, p2, N1, N2, I1, I2
'''
I10, I20, p10, p20, N10, N20 = 20, 30, 50, 70, 10, 20
def sim(K, g, D, iter = 10000, a1 = 0.5, a2 = 0.5, b1 = 0.5, b2 = 0.5, e1 = 0.5, e2 = 0.5, m1 = 0.5, m2 = 0.5, r1 = 0.5, r2 = 0., v1 = 0.5):
    I1_iter, I2_iter, p1_iter, p2_iter, N1_iter, N2_iter = [], [], [], [], [], []
    I1, I2, p1, p2, N1, N2 = I10, I20, p10, p20, N10, N20
    dp1, dp2, dN1, dN2, dI1, dI2 = 0, 0, 0, 0, 0, 0
    for i in range(iter):
        I1_iter.append(I1)
        I2_iter.append(I2)
        p1_iter.append(p1)
        p2_iter.append(p2)
        N1_iter.append(N1)
        N2_iter.append(N2)
        I1 = I1 + dI1
        I2 = I2 + dI2
        p1 = p1 + dp1
        p2 = p2 + dp2
        N1 = N1 + dN1
        N2 = N2 + dN2
        dp1 = a1*b1*I1*(1-p1) - e1*p1 + D*p2
        dp2 = a2*b2*I2*(1-p2) - e2*p2
        dN1 = -m1*N1 + a1*I1 + r1*N1*(1-N1)
        dN2 = -m2*N2 + a2*I2 + r2*N2*(1-N2) - K*N1*N2**g
        dI1 = m1*p1*N1 - v1*I1 - a1*I1
        dI2 = m2*p2*N2 - a2*I2

    return I1_iter, I2_iter, p1_iter, p2_iter, N1_iter, N2_iter

I1_iter, I2_iter, p1_iter, p2_iter, N1_iter, N2_iter = sim(K = 0.5, g = 0.5, D = 0.1)

plt.plot(I1_iter, label = 'I1')
plt.plot(I2_iter, label = 'I2')
plt.plot(p1_iter, label = 'p1')
plt.plot(p2_iter, label = 'p2')
plt.plot(N1_iter, label = 'N1')
plt.plot(N2_iter, label = 'N2')
plt.legend()
plt.show()