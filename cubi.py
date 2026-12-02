from math import gamma
import sys

import numpy as np

# stampa gli array per intero, senza "..."
np.set_printoptions(threshold=sys.maxsize, linewidth=200)


# cubo = np.load("/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/out/cutoff_L6/control/A0_down.npz")
# # print(cubo.files)



# cubiR8 = np.load("/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/A_komega_spindown_iter006.npz")
# # # print(cubiR8.files)
# # print(cubiR8["mu_up"])

import matplotlib.pyplot as plt
from fflo.proxy import *








# ---------------------------------------------------------------------
# config object
# ---------------------------------------------------------------------
class BaseConfig:
    def __init__(self, Polar=np.nan, epsilon_0=np.nan, mu_up=np.nan, mu_down=np.nan):

        self.m_r = 0.5
        self.r = 1.0
        self.m_up = 2 * self.m_r
        self.m_dn = 2 * self.m_r * self.r
        self.M = self.m_up + self.m_dn

        # inputs
        self.Polar = Polar
        self.epsilon_0 = epsilon_0
        self.mu_up = mu_up
        self.mu_down = mu_down

        # total density
        self.ntarget = 1.0

        # MF polarization
        self.Polar_c_mf = self.epsilon_0 * np.sqrt(2 / self.epsilon_0 - 1)

        # density targets
        if np.isfinite(self.Polar):
            self.nuptarget = 0.5 * self.ntarget * (1 + self.Polar)
            self.ndntarget = 0.5 * self.ntarget * (1 - self.Polar)
        else:
            self.nuptarget = 0.5
            self.ndntarget = 0.5

        self.kF_up = np.sqrt(2 * self.nuptarget)
        self.kF_dn = np.sqrt(2 * self.ndntarget)

        # derived placeholders
        self.g = np.nan
        self.h = np.nan
        self.qFFLO = np.nan
        self.k_mu_down = np.nan
        self.k_mu_up = np.nan
        self.k_jump_up = np.nan
        self.k_jump_down = np.nan

        self.update_computed()

    def update_computed(self):
        self.g = 0.5 * np.log(self.epsilon_0 / 2) if self.epsilon_0 > 0 else np.nan

        if (self.mu_up is not None) and (self.mu_down is not None):
            self.h = (self.mu_up - self.mu_down) / 2
            self.qFFLO = np.sqrt(max(self.mu_up, 0)) - np.sqrt(max(self.mu_down, 0))
        else:
            self.h = np.nan
            self.qFFLO = np.nan

        self.k_mu_down = np.sqrt(self.m_dn * self.mu_down) if (self.mu_down is not None and self.mu_down > 0) else 0.0
        self.k_mu_up = np.sqrt(self.m_up * self.mu_up) if (self.mu_up is not None and self.mu_up > 0) else 0.0

    def update(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

        if ("Polar" in kwargs) or ("ntarget" in kwargs):
            P = float(self.Polar) if np.isfinite(self.Polar) else 0.0
            nt = float(self.ntarget)
            self.nuptarget = 0.5 * nt * (1.0 + P)
            self.ndntarget = 0.5 * nt * (1.0 - P)
            self.kF_up = np.sqrt(2 * self.nuptarget)
            self.kF_dn = np.sqrt(2 * self.ndntarget)

        self.update_computed()


# # # global configuration
configuration = BaseConfig()

# eps0=0.1
# configuration.update(epsilon_0= eps0)
# Polar_c_f = configuration.epsilon_0*np.sqrt(2/configuration.epsilon_0-1)
# configuration.update(epsilon_0=0.1, Polar=0.5)
# configuration.update(mu_up=1.501160, mu_down=0.514126)
# eps=5.2450864576e-01
# mu_u=2
# mu_d=0.02
# configuration.update(epsilon_0= eps, mu_up = mu_u, mu_down = mu_d)
# ---------------------------------------------------------------------
# quadrature helpers
# ---------------------------------------------------------------------
def _map_legendre(n, a, b):
    x, w = leggauss(int(n))
    nodes = 0.5 * (x + 1.0) * (b - a) + a
    weights = 0.5 * (b - a) * w
    return nodes, weights



def gl_integrate_1d(func, a, b, n):
    x, w = _map_legendre(n, a, b)
    vals = np.asarray(func(x))
    if vals.shape[0] != n:
        raise ValueError("gl_integrate_1d: bad shape")
    return np.tensordot(w, vals, axes=([0], [0]))


# ---------------------------------------------------------------------
# Gamma and its ingredients
# ---------------------------------------------------------------------
def calculate_z_down(P, w):
    mu_down = configuration.mu_down
    mu_up = configuration.mu_up
    return mu_down - (mu_up / r) - (P ** 2 / m_down) + w


def calculate_z_up(P, w):
    mu_down = configuration.mu_down
    mu_up = configuration.mu_up
    return mu_up - (mu_down / r) - (P ** 2 / m_up) + w


def calculate_A_down(P, w):
    mu_up = configuration.mu_up
    z = calculate_z_down(P, w)
    term1 = z / 2
    term2 = ((P ** 2) / (M * r))
    term3 = np.sign(np.real(z)) * np.sqrt((z / 2) ** 2 - (P ** 2 / (m_down * r)) * mu_up)
    return term1 + term2 + term3


def calculate_A_up(P, w):
    mu_down = configuration.mu_down
    z = calculate_z_up(P, w)
    term1 = z / 2
    term2 = ((P ** 2) / (M * r))
    term3 = np.sign(np.real(z)) * np.sqrt((z / 2) ** 2 - (P ** 2 / (m_up * r)) * mu_down)
    return term1 + term2 + term3


def Gamma(P, w):
    mu_down = configuration.mu_down
    mu_up = configuration.mu_up
    epsilon_0 = configuration.epsilon_0

    term = (P ** 2 / M) - mu_up - mu_down - w
    T2_minus1 = -1 / (8 * np.pi) * np.log(term / (epsilon_0))

    I_F_down = 1 / (8 * np.pi) * (np.log(calculate_A_up(P, w)) - np.log(term) - 1j * np.pi * np.sign(np.imag(w)))
    I_F_up = 1 / (8 * np.pi) * (np.log(calculate_A_down(P, w)) - np.log(term) - 1j * np.pi * np.sign(np.imag(w)))

    if mu_down < 0 and mu_up > 0:
        return 1 / (T2_minus1 - I_F_up)
    elif mu_down >= 0 and mu_up < 0:
        return 1 / (T2_minus1 - I_F_down)
    elif mu_down < 0 and mu_up < 0:
        return 1 / (T2_minus1)
    elif mu_down > 0 and mu_up > 0:
        return 1 / (T2_minus1 - I_F_up - I_F_down)


cuboup = np.load("/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/out/cluster/P0p80_rs/iter015/next_cubes/A_komega_spinup_iter015.npz")

cubodn = np.load("/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/out/cluster/P0p80_rs/iter015/next_cubes/A_komega_spindown_iter015.npz")

# gamma = np.load("/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/pair/pair_gamma_table.npz")
print(cuboup.files)
print(cubodn.files)


print(cubodn["mu_dn"]+ cubodn["sigma0"])
print(cuboup["mu_up"]+ cuboup["sigma0"])




# gamma_97 = np.load("/home/francy/Desktop/iter060/pairbuild/pair/pair_gamma_table.npz")
# gamma_98 = np.load("/home/francy/Desktop/iter026/pairbuild/pair/pair_gamma_table.npz")
# cubodn_98 = np.load("/home/francy/Desktop/iter026/next_cubes/A_komega_spindown_iter026.npz")
# cuboup_98 = np.load("/home/francy/Desktop/iter026/next_cubes/A_komega_spinup_iter026.npz")
# # print(cubo_98.files)


# # print(cubodn_98["epsilon_0"])
# eps0 = 2*np.exp(1.16*2)
# configuration.update(epsilon_0= eps0)


# configuration.update(mu_up=gamma_98["mu_up"] + cuboup_98["sigma0"], mu_down=gamma_98["mu_dn"] + cubodn_98["sigma0"])


# w = gamma_97["omega"]
# index_0 = np.argmin(np.abs(w - 0.0))
# q = gamma_97["q"]
# regamma = gamma_97["ReGamma"][:, index_0]





# w98 = gamma_98["omega"]
# index_0 = np.argmin(np.abs(w98 - 0.0))
# q98 = gamma_98["q"]
# regamma98 = gamma_98["ReGamma"][:, index_0]


# muup = gamma_98["mu_up"] + cuboup_98["sigma0"]
# mudn = gamma_98["mu_dn"] + cubodn_98["sigma0"]





# prange = np.arange(0, 18, 0.0001)
# # exit()
# plt.scatter(q, regamma**-1 +0.122091, label="ReGamma")
# plt.scatter(q98, regamma98**-1 +0.122497, label="ReGamma 98")
# plt.scatter(prange, Gamma(prange, 1j*1e-5)**-1 , label="Gamma")
# plt.xlabel("q") 
# plt.ylabel("ReGamma")
# plt.legend()
# plt.grid()
# plt.show()



w= cubodn["w"]
k_index = 1
print(cubodn["mu_dn"])
k_fdn_index = np.argmin(np.abs(cubodn["k"] - np.sqrt(cubodn["mu_dn"]))) 
k0_index = np.argmin(np.abs(cubodn["k"] - 0.0))   
windex = np.argmin(np.abs(w - 0.0)) 
print(f"k = {cubodn['k'][k_fdn_index]}")


for i in range(1):
    A = cubodn["ImS"][k_fdn_index, :] 

    plt.scatter(w, -A, label="ims")
    plt.plot(w, 25*(np.log(w))**(-2))
    # plt.scatter(w, np.exp(-1/A**1/2 ), label="*(log(omega))^2")

    # plt.scatter(w, np.exp(-A*np.log(w)**2), label="*log(omega)^2")

    # plt.scatter(w, np.exp(-A), label="*1")
    
    plt.ylim((0, 5))
    plt.xlim((-200, 200))
    plt.axhline(y=0, color='r', linestyle='--')
    # plt.ylim((0, 0.5))
    plt.xlabel("w")
    plt.ylabel("imS")
    plt.xticks(np.arange(5, 200, 5))
    plt.legend()


plt.show()









# sum_rule_check = np.trapezoid(cubo["A"][10, :], w)
# print(f"Sum rule check: {sum_rule_check}")


# print(gamma.files)

# index_omega = np.argmin(np.abs(gamma["omega"] - 0.0))   
# print(gamma["omega"][index_omega])

# mudn = gamma["mu_dn"]
# print(gamma["mu_dn"])
# sigma0 = cubo["sigma0"]
# print(cubo["sigma0"])
# muprime = mudn + sigma0
# print(muprime)



# plt.scatter(gamma["q"], gamma["ReInvGamma"][:, 12], label="ReInvGamma")
# plt.xlabel("q")
# plt.ylabel("ReInvGamma")
# plt.legend()
# plt.show()


# print(cubiR8["iteration"])
# for i in cubo.files["k"]:
#     a = cubo[i]
#     print(f"===== {i}  shape={a.shape}  dtype={a.dtype} =====")
#     print(a)
# #     print()



# w_i0 = cubiR8["w"]
# w = w_i0[360]
# print(w)

# def select_index_kf(cubiR8, kf):
#     k = cubiR8["k"]
#     for i in range(len(k)):
#         if np.abs(k[i] - kf) <= 1e-3:
#             return i

# ikf = select_index_kf(cubiR8, np.sqrt(cubiR8["mu_dn"]))
# print(ikf)
# sigma0 = cubiR8["sigma0"]
# resigma0 = cubiR8["ReS"]

# print(type(sigma0))
# print(sigma0.shape)
# print(sigma0)
# print(resigma0[ikf, 360])
# import zipfile

# zipfile.ZipFile('/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/out/cutoff_L6/control/A0_down.npz').extractall('/home/francy/Desktop/FFLO_pristinee/X_FFLO_SLIM/out/cutoff_L6/control/')