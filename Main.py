import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import nbinom

# ---------------------------------------------------------
# Configuración inicial y parámetros teóricos
# ---------------------------------------------------------
# Semilla para reproducibilidad
np.random.seed(42)

# Parámetros de la Binomial Negativa
r = 5
p = 0.4

# Tamaños de muestra solicitados: 10^2, 10^3, 10^4, 10^5
n_sizes = [10**2, 10**3, 10**4, 10**5]

# Generar las 4 muestras independientes
muestras = {n: nbinom.rvs(r, p, size=n) for n in n_sizes}

# Calcular Esperanza y Varianza teóricas
esperanza_teorica = nbinom.mean(r, p)
varianza_teorica = nbinom.var(r, p)

print(f"--- Valores Teóricos ---")
print(f"Esperanza: {esperanza_teorica}")
print(f"Varianza: {varianza_teorica}\n")

# ---------------------------------------------------------
# Parte a) Tablas de frecuencias (ACTUALIZADA)
# ---------------------------------------------------------
print("--- Parte a) Tablas de Frecuencias ---")
for n in n_sizes:
    muestra = muestras[n]

    # Frecuencia absoluta
    valores, frec_abs = np.unique(muestra, return_counts=True)

    # Frecuencia relativa y acumulada
    frec_rel = frec_abs / n
    frec_acum = np.cumsum(frec_rel)

    # Probabilidad teórica P(X=x) para comparar
    prob_teorica = nbinom.pmf(valores, r, p)

    # Crear DataFrame para estructurar la tabla
    df_frec = pd.DataFrame({
        'x': valores,
        'Frec. Absoluta': frec_abs,
        'Frec. Relativa': np.round(frec_rel, 4),
        'Frec. Acumulada': np.round(frec_acum, 4),
        'Prob. Teórica P(X=x)': np.round(prob_teorica, 4)
    })

    # --- NUEVA LÍNEA: Guardar la tabla en un archivo CSV ---
    nombre_archivo = f"tabla_frecuencias_n_{n}.csv"
    # index=False evita que se guarde una columna extra con los números de fila
    # encoding='utf-8-sig' asegura que cualquier programa (como Excel) lea bien el formato
    df_frec.to_csv(nombre_archivo, index=False, encoding='utf-8-sig')

    print(f"\nTabla para n = {n} procesada.")
    print(f"-> Se ha guardado el archivo: '{nombre_archivo}'")
    print(df_frec.head(5).to_string(index=False))
    print("...")

# ---------------------------------------------------------
# Gráfico Parte a): Distribución Teórica vs Empírica
# ---------------------------------------------------------
fig_a, axes_a = plt.subplots(2, 2, figsize=(14, 10))
axes_a = axes_a.flatten()

for i, n in enumerate(n_sizes):
    # Recuperamos los datos que ya calculamos en la Parte a)
    muestra = muestras[n]
    valores, frec_abs = np.unique(muestra, return_counts=True)
    frec_rel = frec_abs / n
    prob_teorica = nbinom.pmf(valores, r, p)
    
    # Gráfico de barras para la empírica
    axes_a[i].bar(valores, frec_rel, alpha=0.6, color='skyblue', edgecolor='black', label='Frec. Empírica')
    # Gráfico de líneas/puntos para la teórica
    axes_a[i].plot(valores, prob_teorica, 'ro-', ms=5, label='Prob. Teórica')
    
    axes_a[i].set_title(f'n = {n}')
    axes_a[i].set_xlabel('x')
    axes_a[i].set_ylabel('Frecuencia / Probabilidad')
    axes_a[i].legend()

fig_a.suptitle('Parte a) - Distribución Teórica vs Empírica', fontsize=16)
plt.tight_layout()
plt.show()

# ---------------------------------------------------------
# Parte b) Boxplots
# ---------------------------------------------------------
plt.figure(figsize=(10, 6))
datos_boxplot = [muestras[n] for n in n_sizes]

plt.boxplot(datos_boxplot, labels=[f"n={n}" for n in n_sizes])
plt.title('Boxplots de la Distribución Binomial Negativa (r=5, p=0.4)')
plt.ylabel('Valores Observados')
plt.xlabel('Tamaño de la Muestra')
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.show()

# Cálculos de cuartiles y mediana
for n in n_sizes:
    Q1 = np.percentile(muestras[n], 25)
    Mediana = np.median(muestras[n])
    Q3 = np.percentile(muestras[n], 75)
    RIC = Q3 - Q1
    lim_inf = Q1 - 1.5 * RIC
    lim_sup = Q3 + 1.5 * RIC
    print(f"n={n} -> Q1: {Q1}, Mediana: {Mediana}, Q3: {Q3}, RIC: {RIC}, Lím Inf: {lim_inf}, Lím Sup: {lim_sup}")

# ---------------------------------------------------------
# Parte c) Esperanza y varianza empíricas vs teóricas
# ---------------------------------------------------------
print("\n--- Parte c) Comparación de Esperanza y Varianza ---")
resultados_c = []
for n in n_sizes:
    esp_emp = np.mean(muestras[n])
    var_emp = np.var(muestras[n], ddof=1)

    resultados_c.append({
        'n': n,
        'Esp. Empírica': round(esp_emp, 4),
        'Esp. Teórica': esperanza_teorica,
        'Var. Empírica': round(var_emp, 4),
        'Var. Teórica': varianza_teorica
    })

df_comp = pd.DataFrame(resultados_c)
print(df_comp.to_string(index=False))

# ---------------------------------------------------------
# Parte d) Histogramas para n=10^2 y n=10^5
# ---------------------------------------------------------
x_max = int(np.max(muestras[10**5]))
x_vals = np.arange(0, x_max + 1)
y_teorico = nbinom.pmf(x_vals, r, p)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histograma para n = 100
n_small = 10**2
bins_small = np.arange(muestras[n_small].min(), muestras[n_small].max() + 2) - 0.5
axes[0].hist(muestras[n_small], bins=bins_small, density=True, alpha=0.6, color='skyblue', edgecolor='black', label='Frec. Relativa (Empírica)')
axes[0].plot(x_vals, y_teorico, 'ro', ms=5, label='P(X=x) (Teórica)')
axes[0].vlines(x_vals, 0, y_teorico, colors='r', lw=2, alpha=0.5)
axes[0].set_title(f'Histograma para n = {n_small}')
axes[0].set_xlabel('X')
axes[0].set_ylabel('Densidad')
axes[0].legend()

# Histograma para n = 100,000
n_large = 10**5
bins_large = np.arange(muestras[n_large].min(), muestras[n_large].max() + 2) - 0.5
axes[1].hist(muestras[n_large], bins=bins_large, density=True, alpha=0.6, color='lightgreen', edgecolor='black', label='Frec. Relativa (Empírica)')
axes[1].plot(x_vals, y_teorico, 'ro', ms=5, label='P(X=x) (Teórica)')
axes[1].vlines(x_vals, 0, y_teorico, colors='r', lw=2, alpha=0.5)
axes[1].set_title(f'Histograma para n = {n_large}')
axes[1].set_xlabel('X')
axes[1].set_ylabel('Densidad')
axes[1].legend()

plt.tight_layout()
plt.show()