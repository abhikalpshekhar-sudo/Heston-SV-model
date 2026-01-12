import numpy as np
import time

class HestonMCQE:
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
        
    def simulate(self, n_sims=10000, n_steps=100):
        dt = self.T / n_steps
        exp_kdt = np.exp(-self.kappa * dt)
        term1 = self.theta * (1 - exp_kdt)
        term2 = (self.sigma**2 * (1 - exp_kdt)) / (4 * self.kappa)
        k1 = 0.5 * dt * (self.kappa * self.rho / self.sigma - 0.5) - self.rho / self.sigma
        k2 = 0.5 * dt * (self.kappa * self.rho / self.sigma - 0.5) + self.rho / self.sigma
        k3 = 0.5 * dt * (1 - self.rho**2)
        k4 = 0.5 * dt * (1 - self.rho**2)
        
        S = np.full(n_sims, np.log(self.S0))
        V = np.full(n_sims, self.v0)
        
        psi_threshold = 1.5
        
        for t in range(n_steps):
            V_prev = V
            m = self.theta + (V_prev - self.theta) * exp_kdt
            s2 = V_prev * (self.sigma**2 * exp_kdt / self.kappa) * (1 - exp_kdt) + \
                 self.theta * (self.sigma**2 / (2 * self.kappa)) * (1 - exp_kdt)**2
            
            psi = s2 / (m**2 + 1e-9)
            
            V_new = np.zeros_like(V)
            U_V = np.random.uniform(0, 1, n_sims)
            idx_quad = psi <= psi_threshold
            if np.any(idx_quad):
                psi_q = psi[idx_quad]
                inv_psi = 1.0 / psi_q
                b2 = 2 * inv_psi - 1 + np.sqrt(2 * inv_psi) * np.sqrt(2 * inv_psi - 1)
                a = m[idx_quad] / (1 + b2)
                b = np.sqrt(b2)
                Z_V = np.random.normal(0, 1, np.sum(idx_quad))
                V_new[idx_quad] = a * (b + Z_V)**2
            
            # Case B: Psi > Threshold -> Low Variance
            idx_exp = psi > psi_threshold
            if np.any(idx_exp):
                psi_e = psi[idx_exp]
                p = (psi_e - 1) / (psi_e + 1)
                beta = (1 - p) / m[idx_exp]
                
                U_sub = U_V[idx_exp]
                V_sub = np.zeros_like(U_sub)
                mask_non_zero = U_sub > p
                V_sub[mask_non_zero] = -1/beta[mask_non_zero] * np.log((1 - U_sub[mask_non_zero]) / (1 - p[mask_non_zero]))
                V_new[idx_exp] = V_sub
            Z_S = np.random.normal(0, 1, n_sims)
            drift = (self.r - 0.5 * (V_prev + V_new)/2) * dt 
            rho_term = (self.rho / self.sigma) * (V_new - V_prev - self.kappa*self.theta*dt)
            kappa_rho_term = (self.kappa * self.rho / self.sigma) * (V_prev + V_new)/2 * dt
            diffusion_term = np.sqrt((1 - self.rho**2) * dt * (V_prev + V_new)/2) * Z_S
            
            S += self.r*dt - 0.5*(V_prev+V_new)/2 * dt + rho_term + kappa_rho_term + diffusion_term
            
            V = V_new
            
        S_final = np.exp(S)
        return np.mean(np.maximum(S_final - self.K, 0)) * np.exp(-self.r * self.T)

if __name__ == "__main__":
    t0 = time.time()
    qe = HestonMCQE(100, 100, 1.0, 0.03, 2.0, 0.04, 0.5, -0.7, 0.04)
    price = qe.simulate(n_sims=50000, n_steps=100)
    print(f"QE MC Price: {price:.4f} (Time: {time.time()-t0:.2f}s)")