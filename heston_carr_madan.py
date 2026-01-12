import numpy as np
from scipy.integrate import quad

class HestonPricer:
    def __init__(self, kappa, theta, sigma, rho, v0, r):
        self.kappa = kappa
        self.theta = theta
        self.sigma = sigma
        self.rho = rho
        self.v0 = v0
        self.r = r

    def heston_char_func(self, u, T):
        xi = self.kappa - self.sigma * self.rho * u * 1j
        d = np.sqrt(xi**2 + self.sigma**2 * (u**2 + 1j * u))
        g = (xi - d) / (xi + d)
        
        term1 = np.exp(1j * u * self.r * T)
        term2 = np.exp((1j * u * self.v0 / self.sigma**2) * (1 - np.exp(-d * T)) / (1 - g * np.exp(-d * T)) * (xi - d))
        term3 = np.exp((self.kappa * self.theta / self.sigma**2) * ((xi - d) * T - 2 * np.log((1 - g * np.exp(-d * T)) / (1 - g))))
        
        return term1 * term2 * term3

    def integrand(self, u, K, T):
        cf = self.heston_char_func(u - 0.5j, T)
        return np.real(np.exp(-1j * u * np.log(K)) * cf / (u**2 + 0.25))

    def price_vanilla_call(self, S0, K, T):
        k = np.log(S0 / K) + self.r * T
        def cf_log_st(phi):
            alpha = -phi*phi/2 - 1j*phi/2
            beta = self.kappa - self.rho*self.sigma*1j*phi
            gamma = self.sigma**2/2
            d = np.sqrt(beta**2 - 4*alpha*gamma)
            g = (beta - d) / (beta + d)
            
            C = (self.kappa * self.theta / self.sigma**2) * ((beta - d)*T - 2*np.log((1 - g*np.exp(-d*T))/(1-g)))
            D = (beta - d) / self.sigma**2 * (1 - np.exp(-d*T)) / (1 - g*np.exp(-d*T))
            
            return np.exp(C + D*self.v0 + 1j*phi*np.log(S0) + 1j*phi*self.r*T)
        def integral_func(phi):
            return np.real(np.exp(-1j * phi * np.log(K)) * cf_log_st(phi) / (1j * phi))

        P1 = 0.5 + 1/np.pi * quad(lambda phi: np.real(np.exp(-1j * phi * np.log(K)) * cf_log_st(phi-1j) / (1j * phi * S0 * np.exp(self.r*T))), 0, 100)[0]
        P2 = 0.5 + 1/np.pi * quad(integral_func, 0, 100)[0]
        
        return S0 * P1 - K * np.exp(-self.r * T) * P2

if __name__ == "__main__":
    hp = HestonPricer(kappa=2.0, theta=0.04, sigma=0.5, rho=-0.7, v0=0.04, r=0.03)
    print(f"Test Call Price: {hp.price_vanilla_call(100, 100, 1.0):.4f}")