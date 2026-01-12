import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from scipy.stats import norm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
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

    def price_vanilla_call(self, S0, K, T):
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

def get_option_data(ticker="SPY"):
    stk = yf.Ticker(ticker)
    try:
        S0 = stk.history(period="1d")['Close'].iloc[-1]
    except:
        S0 = 400.0 
    
    exps = stk.options
    if not exps:
        raise ValueError("No options found")
        
    target_exp = exps[min(3, len(exps)-1)]
    chain = stk.option_chain(target_exp)
    calls = chain.calls
    
    calls = calls[(calls['strike'] > S0 * 0.75) & (calls['strike'] < S0 * 1.25)]
    calls = calls.sort_values(by='openInterest', ascending=False).head(150)
    
    T = (pd.Timestamp(target_exp) - pd.Timestamp.now()).days / 365.0
    
    try:
        r = yf.Ticker("^IRX").history(period="1d")['Close'].iloc[-1] / 100.0
    except:
        r = 0.04
        
    return S0, T, r, calls['strike'].values, calls['lastPrice'].values, calls['impliedVolatility'].values

def bs_vega(S, K, T, r, sigma):
    d1 = (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))
    return S * np.sqrt(T) * norm.pdf(d1)

def calibrate_heston(S0, T, r, strikes, market_prices, market_vols):
    def objective(params):
        kappa, theta, sigma, rho, v0 = params
        if kappa<=0 or theta<=0 or sigma<=0 or v0<=0: return 1e9
        if rho <= -1 or rho >= 1: return 1e9
        
        penalty = 100 if 2*kappa*theta < sigma**2 else 0
            
        pricer = HestonPricer(kappa, theta, sigma, rho, v0, r)
        error = 0
        
        for i, K in enumerate(strikes):
            model_price = pricer.price_vanilla_call(S0, K, T)
            vega = bs_vega(S0, K, T, r, market_vols[i])
            if vega < 1e-4: vega = 1.0
            error += ((model_price - market_prices[i]) / vega)**2
            
        return error + penalty

    x0 = [2.0, 0.04, 0.5, -0.7, 0.04]
    bounds = [(0.1, 10), (0.001, 0.5), (0.01, 2.0), (-0.99, 0.99), (0.001, 0.5)]
    
    res = minimize(objective, x0, method='SLSQP', bounds=bounds, options={'maxiter': 30})
    return res.x

def plot_results(S0, T, r, strikes, mkt_prices, params):
    kappa, theta, sigma, rho, v0 = params
    pricer = HestonPricer(kappa, theta, sigma, rho, v0, r)
    
    model_prices = [pricer.price_vanilla_call(S0, K, T) for K in strikes]
    
    sorted_indices = np.argsort(strikes)
    strikes_sorted = strikes[sorted_indices]
    mkt_prices_sorted = mkt_prices[sorted_indices]
    model_prices_sorted = np.array(model_prices)[sorted_indices]

    plt.figure(figsize=(14, 6))
    
    plt.subplot(1, 2, 1)
    plt.scatter(strikes_sorted, mkt_prices_sorted, c='blue', marker='o', alpha=0.6, label='Market Prices')
    plt.plot(strikes_sorted, model_prices_sorted, 'r-', linewidth=2, label='Calibrated Heston')
    plt.xlabel('Strike')
    plt.ylabel('Price')
    plt.title(f'Calibration Fit (N={len(strikes)})')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2, projection='3d')
    k_range = np.linspace(S0*0.8, S0*1.2, 20)
    t_range = np.linspace(0.1, 2.0, 20)
    X, Y = np.meshgrid(k_range, t_range)
    Z = np.zeros_like(X)
    
    for i in range(len(t_range)):
        pricer_t = HestonPricer(kappa, theta, sigma, rho, v0, r)
        for j in range(len(k_range)):
            Z[i,j] = pricer_t.price_vanilla_call(S0, X[i,j], Y[i,j])
            
    ax = plt.gca()
    ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
    ax.set_xlabel('Strike')
    ax.set_ylabel('Maturity')
    ax.set_zlabel('Price')
    ax.set_title('Heston Price Surface')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    try:
        S0, T, r, strikes, prices, vols = get_option_data("SPY")
        print(f"Data Acquired. S0={S0:.2f}, T={T:.2f}, r={r:.2%}, Points={len(strikes)}")
        
        params = calibrate_heston(S0, T, r, strikes, prices, vols)
        print(f"Calibrated: Kappa={params[0]:.2f}, Theta={params[1]:.2f}, Sigma={params[2]:.2f}, Rho={params[3]:.2f}, V0={params[4]:.2f}")
        
        plot_results(S0, T, r, strikes, prices, params)
    except Exception as e:
        print(f"Error: {e}")