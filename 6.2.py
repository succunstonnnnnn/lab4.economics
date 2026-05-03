import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import odeint

r = 0.0225
b = 0.0003
K = r / b

print("ЗАВДАННЯ 6.2")
print(f"Параметри моделі:  r = {r},  b = {b}")
print(f"Стаціонарні точки: N = 0  та  N = K = {K}")
print()

t_sym = sp.Symbol('t', positive=True)
N_sym = sp.Function('N')

ode = sp.Eq(N_sym(t_sym).diff(t_sym), r * N_sym(t_sym) - b * N_sym(t_sym)**2)

sol_25 = sp.dsolve(ode, N_sym(t_sym), ics={N_sym(0): 25})
sol_85 = sp.dsolve(ode, N_sym(t_sym), ics={N_sym(0): 85})

print("АНАЛІТИЧНИЙ РОЗВ'ЯЗОК:")
print(f"  При N(0) = 25:  N(t) = {sp.simplify(sol_25.rhs)}")
print(f"  При N(0) = 85:  N(t) = {sp.simplify(sol_85.rhs)}")
print()

t_double_sym = sp.solve(sol_25.rhs - 50, t_sym)
t_double = float([x for x in t_double_sym if x.is_real][0])
print(f"Час подвоєння (N: 25 → 50):  t = {t_double:.4f} місяців")
print(f"                            ≈ {t_double/12:.2f} років")
print()

def f(N, _t):
    return r * N - b * N**2

t_grid = np.linspace(0, 400, 4000)
N_25 = odeint(f, 25, t_grid).flatten()
N_85 = odeint(f, 85, t_grid).flatten()

print("Поведінка в майбутньому:")
print(f"  N(0) = 25:  N(400) = {N_25[-1]:.4f}")
print(f"  N(0) = 85:  N(400) = {N_85[-1]:.4f}")
print(f"  Обидві траєкторії прямують до K = {K}.")

_, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(t_grid, N_25, 'g-', lw=2, label='N(0) = 25')
ax.plot(t_grid, N_85, 'r-', lw=2, label='N(0) = 85')
ax.axhline(K, color='black', ls='--', alpha=0.6, label=f'K = {K}')
ax.axvline(t_double, color='blue', ls=':', alpha=0.6,
           label=f't подвоєння ≈ {t_double:.1f} міс.')
ax.axhline(50, color='blue', ls=':', alpha=0.4)
ax.scatter([t_double], [50], color='blue', s=60, zorder=5)
ax.set_xlabel('t, місяці')
ax.set_ylabel('N(t)')
ax.set_title('Динаміка популяції оленів')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
t_zoom = np.linspace(0, 300, 2000)
N_25_z = odeint(f, 25, t_zoom).flatten()
N_85_z = odeint(f, 85, t_zoom).flatten()
ax.plot(t_zoom, N_25_z, 'g-', lw=2, label='N(0) = 25 (зростає)')
ax.plot(t_zoom, N_85_z, 'r-', lw=2, label='N(0) = 85 (спадає)')
ax.axhline(K, color='black', ls='--', alpha=0.6, label=f'K = {K}')
ax.set_xlabel('t, місяці')
ax.set_ylabel('N(t)')
ax.set_title('Перші 300 місяців')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('zavdannya_6_2_dynamics.png', dpi=130)
plt.show()

print()
print("ВИСНОВКИ:")
print(f"  • Стаціонарна точка N = 0  є НЕСТІЙКОЮ.")
print(f"  • Стаціонарна точка N = K = {K} є СТІЙКОЮ.")
print(f"  • При N(0) = 25 популяція ЗРОСТАЄ до {K}.")
print(f"  • При N(0) = 85 популяція СПАДАЄ до {K}.")
print(f"  • Час подвоєння: ≈ {t_double:.2f} місяців.")
print()
print("  ТИП ПОПУЛЯЦІЇ: логістичний (K-стратегія).")