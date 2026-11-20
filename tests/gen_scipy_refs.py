"""Regenerate the scipy reference values embedded in tests/test_closed_forms.cpp.
Run: ~/.venvs/mcpar/bin/python tests/gen_scipy_refs.py"""
import numpy as np
from scipy.stats import norm
from scipy import integrate

def bs(s, k, r, sig, t, call=True):
    d1 = (np.log(s / k) + (r + sig**2 / 2) * t) / (sig * np.sqrt(t)); d2 = d1 - sig * np.sqrt(t)
    return s * norm.cdf(d1) - k * np.exp(-r * t) * norm.cdf(d2) if call else k * np.exp(-r * t) * norm.cdf(-d2) - s * norm.cdf(-d1)

print("// Black-Scholes (s0, K, r, sigma, T, call, value)")
for p in [(100,100,.05,.2,1),(100,90,.03,.3,.5),(50,60,.01,.45,2),(120,100,.0,.15,.25)]:
    for c in (True, False):
        print("{%s, %s, %.17g}," % (", ".join(repr(float(x)) for x in p), "true" if c else "false", bs(*p, call=c)))
print("// inverse normal CDF (p, scipy.norm.ppf)")
for p in [1e-12, 1e-6, 0.001, 0.01, 0.025, 0.3, 0.5, 0.7, 0.975, 0.99, 1-1e-6]:
    print("{%r, %.17g}," % (p, norm.ppf(p)))
print("// geometric Asian by numerical integration over lognormal G (s0,K,r,sig,T,m,value)")
for (s,k,r,sig,t,m) in [(100,100,.05,.2,1,12),(100,95,.03,.35,.5,50)]:
    mu = np.log(s) + (r - sig**2/2) * t * (m+1)/(2*m); v = sig**2 * t * (m+1)*(2*m+1)/(6*m*m)
    f = lambda z: max(np.exp(mu + np.sqrt(v)*z) - k, 0) * norm.pdf(z)
    val = np.exp(-r*t) * integrate.quad(f, -12, 12, limit=400, epsabs=1e-13, epsrel=1e-13)[0]
    print("{%r, %r, %r, %r, %r, %d, %.17g}," % (float(s),float(k),r,sig,float(t),m,val))
print("// single-asset VaR: units, s0, mu, sigma, h, alpha, var (scipy lognorm ppf)")
for (u,s,mu,sig,h,a) in [(1000,100,.07,.25,0.0396825,.99),(10,50,0.0,.4,1/252,.95)]:
    from scipy.stats import lognorm
    q = lognorm.ppf(1-a, s=sig*np.sqrt(h), scale=np.exp(np.log(s)+(mu-sig**2/2)*h))
    print("{%r, %r, %r, %r, %r, %r, %.17g}," % (float(u),float(s),mu,sig,h,a,u*s - u*q))
