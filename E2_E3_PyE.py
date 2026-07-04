

# ===================================
# Codigo de ejercicio 2, distribución continua: GAMMA
# ===================================

import numpy as np
from scipy.stats import gamma
import matplotlib.pyplot as plt
from typing import Literal


def Ejercicio_2(alpha: float,beta: float ,n: float, plot:Literal["Y", "N"]):

    # Es necesario definir si se quiere las graficas o no usando "Y" si si y "N" si no!
    
    # Cargo los paquetes necesarios
    import numpy as np
    from scipy.stats import gamma
    import matplotlib.pyplot as plt

    r = gamma.rvs(alpha, scale = 1 / beta, size=n) # Generador de valores aleatorios en distribucion gamma
    k = int(np.ceil(1 + 3.322 * np.log10(n))) # k, cantidad de clases, Regla de Sturges
    min_r = min(r) # Minimo de valores aleatorios
    max_r = max(r) # Maximo de valores aleatorios

    rango = max_r - min_r 
    intervalo = rango/k # Largo de intervalo

    Tabla = [[],[],[],[]] # Se define una lista con 4 listas correspondientes a los 4 items pedidos en la parte a)
    # Tabla[0] = Marca de clase, Tabla[1] = Frecuencia absoluta, Tabla[2] = Frecuencia relativa, Tabla[3] = Frecuencia acumulada

    # Variables auxiliares
    b = min_r # Valor minimo de box, empieza siendo el valor minimo de la muestra
    count = 0
    rel = 0 

    for i in range(k): # Iteración para cada clase
        
        c = b + intervalo # Variable auxiliar, corresponde al valor maximo de cada box

        Tabla[0].append(float(round((b+c)/2,4))) # Agrega la marca de clase, lo redondea a 4 cifras
        
        for j in range(n): # Para cada valor de aleatorio de gamma.rvs
            if r[j] >= b and r[j]<c: # Chequeo si el valor entra en el box actual
                count = count + 1 # En ese caso, se agrega a la frecuencia absoluta

        Tabla[1].append(float(count)) # Agrega la cantidad de ocurrencias dentro de la clase (frecuencia absoluta)
        Tabla[2].append(round(count/n,4)) # Agrega el porcentaje de ocurrencias dentro de la clase (frecuencia relativa)
        rel = rel + (count/n) 
        Tabla[3].append(round(rel,4)) # Agrega la frecuencia acumulada, notar que no se resetea la variable rel
        count = 0 # Resetea el contador
        b = c # Define el final del box anterior como el inicio del nuevo

    # Parte C: Esperanza y varianza empirica

    esp = 0 # Esperanza
    esp_2 = 0 # Esperanza al cuadrado

    for i in range(len(Tabla[0])): # Recorro los resultados
        esp = esp + (Tabla[0][i]*Tabla[2][i]) # Marca de clase * Frecuencia relativa
        esp_2 = esp_2 + ((pow(Tabla[0][i],2))*Tabla[2][i]) # (Marca de clase ^ 2) * Frecuencia relativa

    var_exp = esp_2 - pow(esp,2) # Varianza experimental

    
    # Usando funciones incluidas, obtengo los resultados teoricos
    mean, var = gamma.stats(alpha, scale = 1/beta, moments='mv') 

    # Errores absolutos
    error_esp = round(((mean-esp)/mean)*100,3)
    error_var = round(((var-var_exp)/var)*100,3)

    # Imprimir resultados
    print("Para una muestra aleatoria de "+str(n)+" valores y "+str(k)+" clases, se construye la siguiente tabla:")
    
    # Se imprimen en fila lo que serian las columnas

    print("Marca de clase:")
    print(Tabla[0])
    print("Frecuencia absoluta:")
    print(Tabla[1])
    print("Frecuencia relativa:")
    print(Tabla[2])
    print("Relativa acumulada:")
    print(Tabla[3])

    #Parte C:
    print("Se comparan los resultados teóricos con los experimentales")
    print("Esperanza teórica: "+str(round(mean,3)))
    print("Esperanza experimental: "+str(round(esp,3)))
    print("Error: "+str(error_esp)+" %")

    print("Varianza teórica: "+str(round(var,3)))
    print("Varianza experimental: "+str(round(var_exp,3)))
    print("Error: "+str(error_var)+" %")
    print("\n")

    # Ploteo de resultados, comparacion entre teoricos y experimentales

    if plot == "Y": # Si se elige mostrar los ploteos

        x = np.linspace(gamma.ppf(0.01, alpha), gamma.ppf(0.99, alpha), 100) 
        y = gamma.pdf(x, alpha, loc = 0, scale = 1/beta)
        ax = plt.plot(x, y,'r-', lw=4, alpha=0.8, ls = "--", label='Valores teóricos')

        # Es necesario escalar las frecuencias absolutas para apreciar la tendencia

        escala = float(max(y)/max(Tabla[1])) # La escala se define como el cociente entre el valor maximo teórico y el experimental
        y_escala = [] # Lista con valores a plottear
        for i in range(len(Tabla[1])): # Para cada valor de la frecuencia absoluta
            y_escala.append(Tabla[1][i]*escala) # Escalo el valor al de los valores aleatorios

        plt.plot(Tabla[0],y_escala, marker = 'o', label='Frecuencia absoluta experimental \n(Normalizado)') # Valores experimentales
        
        # Parametros de ploteo
        
        plt.title("Distribucion teorica vs distribucion experimental con \n"+str(n)+ " muestras y "+str(k)+" clases" ) # Titulo
        plt.legend() # Leyenda
        plt.xlim(0,max_r) # Define el maximo en el eje x al valor mas alto aleatorio
        
        print("Cierre grafica para continuar...")
        print("\n")
        
        plt.show()

    #Devuelve valores necesario para otras partes

    return(r,alpha,beta,Tabla[0],y_escala)


# Ejercicio 2, Parte B




def E2_parte_B(n1,n2,n3,n4):

    # Cuartiles y mediana, notar que el cuartil del 50% es la mediana!

    q1_1, m_1, q3_1 = np.percentile(n1,[25,50,75])
    q1_2, m_2, q3_2 = np.percentile(n2,[25,50,75])
    q1_3, m_3, q3_3 = np.percentile(n3,[25,50,75])
    q1_4, m_4, q3_4 = np.percentile(n4,[25,50,75]) 

    # Rango intercuartílico de cada muestra

    inter_1 = q3_1 - q1_1
    inter_2 = q3_2 - q1_2
    inter_3 = q3_3 - q1_3
    inter_4 = q3_4 - q1_4 

    # Presentar en un mismo grafico los 4 boxplots

    datos = [n1, n2, n3, n4]
    labels = ["n = 100", "n = 1.000", "n = 10.000", "n = 100.000"]

    fig, eje = plt.subplots(figsize=(8,5))
    

    eje.boxplot(datos)

    eje.set_xticks([1, 2, 3, 4])
    eje.set_xticklabels(labels)

    eje.set_title("Diagrama de caja para diferentes n")

    # Resultados para cada muestra 

    print("Para n = 100 se obtiene:")
    print("Q1 = "+str(q1_1)+" Q2 = "+str(m_1)+" Q3 = "+str(q3_1))
    print("Mediana = "+str(m_1))
    print("Rango intercuartílico: "+str(inter_1))
    
    print("Para n = 1000 se obtiene:")
    print("Q1 = "+str(q1_2)+" Q2 = "+str(m_2)+" Q3 = "+str(q3_2))
    print("Mediana = "+str(m_2))
    print("Rango intercuartílico: "+str(inter_2))

    print("Para n = 10.000 se obtiene:")
    print("Q1 = "+str(q1_3)+" Q2 = "+str(m_3)+" Q3 = "+str(q3_3))
    print("Mediana = "+str(m_3))
    print("Rango intercuartílico: "+str(inter_3))

    print("Para n = 100.000 se obtiene:")
    print("Q1 = "+str(q1_4)+" Q2 = "+str(m_4)+" Q3 = "+str(q3_4))
    print("Mediana = "+str(m_4))
    print("Rango intercuartílico: "+str(inter_4))

    plt.show()

# Necesito generar los valores aleatorios:

n10_2 , a , b , x1, y1 = Ejercicio_2(2,3,100,"Y") # Subindice 1
# Necesito guardar el valor utilizado de alpha y beta 
# Es el mismo para los 4 por eso lo hago en el primero e ignoro los demas
n10_3 , _  , _ , x2 , y2 = Ejercicio_2(2,3,1000,"Y") # Subindice 2
n10_4 , _  , _ , x3 , y3 = Ejercicio_2(2,3,10000,"Y") # Subindice 3
n10_5 , _  , _ , x4, y4 = Ejercicio_2(2,3,100000,"Y") # Subindice 4

E2_parte_B(n10_2,n10_3,n10_4,n10_5)

# Grafico 4 subplots Parte A
# Grafico, con afan de comparar, las 4 distribuciones en una figura sola

fig, axs = plt.subplots(2, 2, figsize=(10, 8))

x = np.linspace(gamma.ppf(0.01, a), gamma.ppf(0.99, a), 100) 
y = gamma.pdf(x, a, loc = 0, scale = 1/b)

axs[0,0].plot(x, y,'r-', lw=3, alpha=0.8, ls = "--", label= "Teórico")
axs[0,0].plot(x1, y1, marker = 'o', label= "Experimental")
axs[0,0].set_title("n = 100")
axs[0,0].legend()
axs[0,0].set_xlim(0,max(x1))

axs[0,1].plot(x, y, 'r-', lw=3, alpha=0.8, ls = "--")
axs[0,1].plot(x2, y2, marker = 'o')
axs[0,1].set_title("n = 1000")
axs[0,1].set_xlim(0,max(x2))

axs[1,0].plot(x, y, 'r-', lw=3, alpha=0.8, ls = "--")
axs[1,0].plot(x3, y3, marker = 'o')
axs[1,0].set_title("n = 10.000")
axs[1,0].set_xlim(0,max(x3))

axs[1,1].plot(x, y, 'r-', lw=3, alpha=0.8, ls = "--")
axs[1,1].plot(x4, y4, marker = 'o')
axs[1,1].set_title("n = 100.000")
axs[1,1].set_xlim(0,max(x4))

fig.suptitle("Comparativa entre diferentes cantidades de valores aleatorios")
fig.supxlabel("Evento")
fig.supylabel("Densidad de probabilidad")

plt.tight_layout()
plt.show()


# Ejercicio 2, Parte D, uso los datos ya generados para la parte B

# Genero la densidad teórica

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)

x = np.linspace(gamma.ppf(0.01, a), gamma.ppf(0.99, a), 100)  # Valores de x para distribucion utilizada antes
y = gamma.pdf(x, a, loc=0, scale=1/b)  # Gamma teorica para alpha y beta

# Subplot 1: Teórica + n = 100
ax = axes[0]
ax.plot(x, y, 'g-', lw=2, alpha=0.8, label="Gamma teórica", ls="--")
ax.hist(n10_2, density=True, bins='auto', histtype='stepfilled', alpha=0.4,
        edgecolor='black', linewidth=1, label='n = 100')
ax.set_title("Teórica vs n = 100")

# Subplot 2: Teórica + n = 100.000
ax = axes[1]
ax.plot(x, y, 'g-', lw=2, alpha=0.8, label="Gamma teórica", ls="--")
ax.hist(n10_4, density=True, bins='auto', histtype='stepfilled', alpha=0.6,
        color='orange', label='n = 100.000')
ax.set_title("Teórica vs n = 100.000")

# Subplot 3: Teórica + ambos histogramas
ax = axes[2]
ax.plot(x, y, 'g-', lw=2, alpha=0.8, label="Gamma teórica", ls="--")
ax.hist(n10_2, density=True, bins='auto', histtype='stepfilled', alpha=0.4,
        edgecolor='black', linewidth=1, label='n = 100')
ax.hist(n10_4, density=True, bins='auto', histtype='stepfilled', alpha=0.6, label='n = 100.000')
ax.set_title("Teórica vs ambos histogramas")

# Atributos comunes a los tres
for ax in axes:
    ax.set_xlabel("Evento")
    ax.set_xlim(0, 4)
    ax.legend()

axes[0].set_ylabel("Probabilidad")
fig.suptitle("Histograma de valores simulados vs distribución teórica", fontsize=14)

plt.tight_layout()
plt.show()



# ===================================
# Codigo de ejercicio 3, distribución continua: GAMMA
# ===================================

# Parte 1:

def E3_Parte_A(alpha,beta,n):

    import numpy as np
    from scipy.stats import gamma
    import matplotlib.pyplot as plt

    muestra = gamma.rvs(alpha, scale = 1 / beta, size=n) # Muestra de 3000 valores

    #Media empírica de la muestra

    suma = 0
    for i in range(len(muestra)):
        suma = suma + muestra[i]
    
    media = suma/(len(muestra)) # Media empirica

    mu, var = gamma.stats(alpha, scale = 1 / beta, moments='mv') # Media y varianza teorica
    
    std = pow(var,1/2) # Deviacion estandar

    media_estandar = pow(n,1/2)*(media-mu)/std # Parte C
    
    return(media_estandar, media, mu, var)


# Parte 2:

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

k = 1000 # Cantidad de muestras aleatorias simples de n = 3000

dist = [] # Se define una lista que contendrá los valores de media estandarizada para cada muestra aleatoria

for i in range(k): # 10000 veces
    dist.append(E3_Parte_A(2,3,3000)[0]) # Se calcula la media estandar y se apenda a la lista


# Normal estandar X ~ N(0,1)
mu = 0
sigma = 1

x = np.linspace(mu - 4*sigma, mu + 4*sigma, 100) # Valores de x desde -4 sigma a +4 sigma
normal = norm.pdf(x, mu, sigma) # Curva normal

# Grafica

plt.plot(x, normal, label= "Distribución normal teórica", color='blue')
plt.hist(dist, density=True, bins='auto', histtype='stepfilled', alpha=0.4, label = "Valores estandarizados")
plt.title('Distribición normal vs 10000 medias empiricas')
plt.xlabel('Valores')
plt.ylabel('Densidad de probabilidad')
plt.grid(True, alpha=0.3)
plt.legend( loc = 'upper center' , ncol = 2)
plt.ylim(0,0.55)
plt.show()



