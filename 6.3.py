import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.integrate import odeint

a1, b12, c1 = 2.0, 0.1, 0.05
a2, b21, c2 = 1.0, 0.1, 0.10

print("ЗАВДАННЯ 6.  СИСТЕМА ЛОТКИ-ВОЛЬТЕРРИ")
print(f"Параметри:  a1={a1}, b12={b12}, c1={c1}")
print(f"            a2={a2}, b21={b21}, c2={c2}")
print()

N1s, N2s = sp.symbols('N1 N2', real=True)
eq1 = a1*N1s - b12*N1s*N2s - c1*N1s**2
eq2 = -a2*N2s + b21*N1s*N2s - c2*N2s**2
equilibria = sp.solve([eq1, eq2], [N1s, N2s])

print("Точки рівноваги:")
phys_eq = []
for e in equilibria:
    n1, n2 = float(e[0]), float(e[1])
    mark = ""
    if n1 >= 0 and n2 >= 0:
        phys_eq.append((n1, n2))
        if n1 > 0 and n2 > 0:
            mark = "  <-- НЕТРИВІАЛЬНА"
        elif n1 == 0 and n2 == 0:
            mark = "  (тривіальна)"
        else:
            mark = "  (на осі)"
    else:
        mark = "  (нефізична)"
    print(f"  ({n1:.3f}, {n2:.3f}){mark}")
print()

J = sp.Matrix([[sp.diff(eq1, N1s), sp.diff(eq1, N2s)],
               [sp.diff(eq2, N1s), sp.diff(eq2, N2s)]])
n1_eq, n2_eq = 20.0, 10.0
J_at = J.subs({N1s: n1_eq, N2s: n2_eq})
eigvals = [complex(v) for v in J_at.eigenvals().keys()]
re_parts = [ev.real for ev in eigvals]
stab = "СТІЙКА (всі Re(λ) < 0)" if all(r < 0 for r in re_parts) else "НЕСТІЙКА"
print(f"Якобіан у точці ({n1_eq}, {n2_eq}):")
sp.pprint(J_at)
print(f"\nВласні числа: {eigvals}")
print(f"Стійкість: {stab}")
print()

def system(N, _t):
    n1, n2 = N
    dn1 = a1*n1 - b12*n1*n2 - c1*n1**2
    dn2 = -a2*n2 + b21*n1*n2 - c2*n2**2
    return [dn1, dn2]

ic_main = [5.0, 2.0]
extra_ics = [[10, 5], [30, 5], [25, 15], [15, 20], [40, 2], [3, 8]]
t_grid = np.linspace(0, 30, 5000)
sol_main = odeint(system, ic_main, t_grid)

_, axes = plt.subplots(1, 2, figsize=(14, 6))

ax = axes[0]
ax.plot(t_grid, sol_main[:, 0], 'b-', lw=2, label='N1(t) — жертва')
ax.plot(t_grid, sol_main[:, 1], 'r-', lw=2, label='N2(t) — хижак')
ax.axhline(n1_eq, color='blue', ls='--', alpha=0.4, label=f'N1* = {n1_eq:.0f}')
ax.axhline(n2_eq, color='red',  ls='--', alpha=0.4, label=f'N2* = {n2_eq:.0f}')
ax.set_xlabel('t')
ax.set_ylabel('Чисельність')
ax.set_title(f'Динаміка популяцій (N1(0)={ic_main[0]}, N2(0)={ic_main[1]})')
ax.legend()
ax.grid(True, alpha=0.3)

ax = axes[1]
N1_max, N2_max = 50, 30
n1_v = np.linspace(0.5, N1_max, 22)
n2_v = np.linspace(0.5, N2_max, 18)
N1g, N2g = np.meshgrid(n1_v, n2_v)
DN1 = a1*N1g - b12*N1g*N2g - c1*N1g**2
DN2 = -a2*N2g + b21*N1g*N2g - c2*N2g**2
M = np.hypot(DN1, DN2)
M[M == 0] = 1.0
ax.quiver(N1g, N2g, DN1/M, DN2/M, M, cmap='Greys', alpha=0.45,
          pivot='mid', scale=35, width=0.0028)

ax.plot(sol_main[:, 0], sol_main[:, 1], 'b-', lw=2.2,
        label=f'Траєкторія, старт ({ic_main[0]}, {ic_main[1]})')
ax.plot(*ic_main, 'bo', ms=8)

for ic in extra_ics:
    sol = odeint(system, ic, t_grid)
    ax.plot(sol[:, 0], sol[:, 1], '-', lw=1, alpha=0.55)
    ax.plot(*ic, 'o', ms=4, alpha=0.6)

labels_done = set()
for (n1, n2) in phys_eq:
    if n1 > 0 and n2 > 0:
        ax.plot(n1, n2, 'r*', ms=22, mec='black', mew=1.2,
                label=f'Нетривіальна рівновага ({n1:.0f}, {n2:.0f})')
    else:
        lbl = 'Тривіальні рівноваги' if 'triv' not in labels_done else None
        labels_done.add('triv')
        ax.plot(n1, n2, 'ks', ms=10, mfc='white', mew=1.5, label=lbl)

ax.set_xlim(0, N1_max)
ax.set_ylim(0, N2_max)
ax.set_xlabel('N1 (жертва)')
ax.set_ylabel('N2 (хижак)')
ax.set_title('Фазовий портрет з точками рівноваги')
ax.legend(loc='upper right', fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('zavdannya_6_lotka_volterra.png', dpi=130)
plt.show()

print("ВИСНОВКИ:")
print(f"  • Нетривіальна рівновага: (20, 10) — {stab.lower()}.")
print(f"  • Власні числа: комплексні з від'ємною дійсною частиною → стійкий фокус.")
print(f"  • Усі траєкторії збігаються до точки (20, 10) — стале співіснування.")
print(f"  • Внутрішньовидова конкуренція (c1, c2 > 0) гасить коливання.")