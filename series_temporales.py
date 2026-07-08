import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==========================
# DATASET
# ==========================

datos = {
    "Mes": [
        "2024-01","2024-02","2024-03","2024-04","2024-05","2024-06",
        "2024-07","2024-08","2024-09","2024-10","2024-11","2024-12",
        "2025-01","2025-02","2025-03","2025-04","2025-05","2025-06",
        "2025-07","2025-08","2025-09","2025-10","2025-11","2025-12"
    ],
    "Ventas":[
        120,128,135,142,150,160,
        170,175,182,190,210,260,
        150,158,165,175,185,195,
        205,215,225,235,250,330
    ]
}

df = pd.DataFrame(datos)

# ==========================
# PREPARACIÓN
# ==========================

df["Mes"] = pd.to_datetime(df["Mes"])
df["Tiempo"] = np.arange(len(df))

print("="*50)
print("DATASET")
print(df)

print("\n")
print("="*50)
print("ESTADÍSTICAS DESCRIPTIVAS")
print(df["Ventas"].describe())

# ==========================
# GRÁFICA 1
# ==========================

plt.figure(figsize=(10,5))
plt.plot(df["Mes"],df["Ventas"],marker='o')
plt.title("Serie Temporal de Ventas")
plt.xlabel("Mes")
plt.ylabel("Ventas")
plt.grid(True)
plt.tight_layout()
plt.show()

# ==========================
# MODELO
# ==========================

X = df[["Tiempo"]]
y = df["Ventas"]

modelo = LinearRegression()
modelo.fit(X,y)

predicciones = modelo.predict(X)

# ==========================
# MÉTRICAS
# ==========================

mae = mean_absolute_error(y,predicciones)
mse = mean_squared_error(y,predicciones)
rmse = np.sqrt(mse)

print("\n")
print("="*50)
print("MÉTRICAS")
print(f"MAE : {mae:.2f}")
print(f"MSE : {mse:.2f}")
print(f"RMSE: {rmse:.2f}")

# ==========================
# GRÁFICA 2
# ==========================

plt.figure(figsize=(10,5))
plt.plot(df["Mes"],y,label="Ventas reales")
plt.plot(df["Mes"],predicciones,label="Pronóstico",linewidth=3)
plt.legend()
plt.grid(True)
plt.title("Ventas reales vs Modelo")
plt.tight_layout()
plt.show()

# ==========================
# PRONÓSTICO
# ==========================

futuro = np.arange(len(df),len(df)+4).reshape(-1,1)

pronostico = modelo.predict(futuro)

meses = [
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04"
]

print("\n")
print("="*50)
print("PRONÓSTICO")

for m,v in zip(meses,pronostico):
    print(m,"->",round(v,2))

# ==========================
# GRÁFICA 3
# ==========================

plt.figure(figsize=(8,5))
plt.plot(df["Tiempo"],y,marker='o',label="Histórico")
plt.plot(futuro,pronostico,
         marker='o',
         linestyle='--',
         label="Pronóstico")
plt.legend()
plt.grid(True)
plt.title("Pronóstico de Ventas")
plt.tight_layout()
plt.show()

# ==========================
# DATOS ATÍPICOS
# ==========================

media = df["Ventas"].mean()
desv = df["Ventas"].std()

df["ZScore"] = (df["Ventas"]-media)/desv

atipicos = df[np.abs(df["ZScore"])>1.5]

print("\n")
print("="*50)
print("DATOS ATÍPICOS")
print(atipicos[["Mes","Ventas","ZScore"]])

# ==========================
# GRÁFICA 4
# ==========================

plt.figure(figsize=(10,5))
plt.plot(df["Mes"],df["Ventas"],marker='o')

plt.scatter(
    atipicos["Mes"],
    atipicos["Ventas"],
    color='red',
    s=100,
    label="Atípicos"
)

plt.legend()
plt.grid(True)
plt.title("Detección de Datos Atípicos")
plt.tight_layout()
plt.show()

# ==========================
# TABLA FINAL
# ==========================

resultado = df.copy()
resultado["Predicción"] = predicciones.round(2)

print("\n")
print("="*50)
print("TABLA FINAL")
print(resultado)