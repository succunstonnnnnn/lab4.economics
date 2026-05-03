
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

beta = 626.2
delta = 600.0
p = 0.2

def f(N, _t):
    return beta * N**2 / (1 + N) - delta * N - p * N**2

a_coef = p
b_coef = -(beta - delta - p)
c_coef = delta

D = b_coef**2 - 4 * a_coef * c_coef
N_lower = (-b_coef - np.sqrt(D)) / (2 * a_coef)
N_upper = (-b_coef + np.sqrt(D)) / (2 * a_coef)

print("ЗАВДАННЯ 6.1")
print(f"Стаціонарні точки рівняння dN/dt = 0:")
print(f"  N0 = 0")
print(f"  Нижня критична межа N_low  = {N_lower:.4f}")
print(f"  Верхня критична межа N_up  = {N_upper:.4f}")
print(f"  Половина нижньої межі     = {N_lower/2:.4f}")
print(f"  Різниця між межами        = {N_upper - N_lower:.4f}")
print(f"  Середина між межами       = {(N_lower + N_upper)/2:.4f}")

half_low = N_lower / 2
mid = (N_lower + N_upper) / 2
half_diff = (N_upper - N_lower) / 2

cases = [
    ("а) менше за половину нижньої межі",   half_low - 5,      "tab:blue"),
    ("б) більше за половину нижньої межі",  half_low + 5,      "tab:cyan"),
    ("в) дорівнює нижній критичній межі",   N_lower,           "tab:green"),
    ("г1) між межами (менше середини)",     mid - half_diff/2, "tab:olive"),
    ("г2) між межами (більше середини)",    mid + half_diff/2, "tab:orange"),
    ("д) дорівнює верхній критичній межі",  N_upper,           "tab:red"),
    ("е) перевищує верхню межу",            N_upper + 20,      "tab:purple"),
]

t = np.linspace(0, 2.0, 4000)

plt.figure(figsize=(11, 7))
for label, N0, color in cases:
    sol = odeint(f, N0, t)
    plt.plot(t, sol, label=f"{label}, N(0)={N0:.2f}", color=color, lw=2)
    print(f"  N(0)={N0:7.2f} -> N(t={t[-1]:.2f}) = {sol[-1, 0]:10.4f}")

plt.axhline(N_lower, color="black", ls="--", lw=1, alpha=0.6,
            label=f"Нижня межа = {N_lower:.1f}")
plt.axhline(N_upper, color="black", ls=":",  lw=1, alpha=0.6,
            label=f"Верхня межа = {N_upper:.1f}")
plt.axhline(0, color="gray", lw=0.5)
plt.title("Завдання 6.1. Динаміка популяції для різних початкових умов")
plt.xlabel("t")
plt.ylabel("N(t)")
plt.legend(loc="best", fontsize=8)
plt.grid(True, alpha=0.3)
plt.ylim(-10, N_upper + 40)
plt.tight_layout()
plt.savefig("zavdannya_6_1_dynamics.png", dpi=130)
plt.show()

print()
print("ВИСНОВКИ:")
print(f"  • Нижня межа N_low = {N_lower:.1f} є НЕСТІЙКОЮ точкою рівноваги.")
print(f"  • Верхня межа N_up = {N_upper:.1f} є СТІЙКОЮ точкою рівноваги.")
print(f"  • Точка N = 0 є стійкою (популяція вимирає).")
print()
print("  а) N(0) < N_low/2  →  популяція швидко вимирає (N → 0).")
print("  б) N(0) > N_low/2, але < N_low → популяція все одно вимирає.")
print("  в) N(0) = N_low    →  нестійка рівновага (теоретично статична).")
print("  г) N_low < N(0) < N_up → популяція зростає до N_up.")
print("  д) N(0) = N_up     →  стійка рівновага, N залишається сталою.")
print("  е) N(0) > N_up     →  популяція спадає до N_up.")