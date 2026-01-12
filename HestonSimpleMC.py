import numpy as np
import time

class HestonMCSimple:
    def __init__(self, S0, K, T, r, kappa, theta, sigma, rho, v0):
        self.S0 = S0
        self.K = K
        self.T = T
        self.r = r
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.v0 = v0

    def simulate(self, n_sims=10000, n_steps=252):
        dt = self.T / n_steps
        sqrt_dt = np.sqrt(dt)
        S = np.full(n_sims, self.S0)
        V = np.full(n_sims, self.v0)
        for i in range(n_steps):
            Z1 = np.random.normal(0, 1, n_sims)
            Z2 = np.random.normal(0, 1, n_sims)
            Z_V = Z1
            Z_S = self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2
            V_pos = np.maximum(V, 0)
            V_new = V + self.kappa * (self.theta - V_pos) * dt + self.sigma * np.sqrt(V_pos) * sqrt_dt * Z_V
            S_new = S * np.exp((self.r - 0.5 * V_pos) * dt + np.sqrt(V_pos) * sqrt_dt * Z_S)
            V = V_new
            S = S_new
            
        return np.mean(np.maximum(S - self.K, 0)) * np.exp(-self.r * self.T)

if __name__ == "__main__":
    t0 = time.time()
    mc = HestonMCSimple(100, 100, 1.0, 0.03, 2.0, 0.04, 0.5, -0.7, 0.04)
    price = mc.simulate(n_sims=50000, n_steps=100)
    print(f"Simple MC Price: {price:.4f} (Time: {time.time()-t0:.2f}s)")