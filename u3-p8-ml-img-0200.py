import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
# Alejandra Rivera Valenzuela NC = 0200
# 1. Crear la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# 2. Datos climáticos de 12 ciudades (ejercicio de número de lista)
datos_clima = {
    "Ciudad_ID": [f"CTY-{i:03d}" for i in range(1, 13)],
    "Temp_Promedio_C": [34, 36, 33, 35, 28, 30, 27, 29, 8, 10, 6, 9],
    "Lluvia_Anual_mm": [80, 110, 60, 95, 2400, 2800, 2200, 2600, 650, 720, 600, 700],
    "Bioma": [
        "Desierto", "Árido", "Desierto", "Estepa",
        "Selva Tropical", "Monzón", "Selva Tropical", "Bosque Húmedo",
        "Tundra / Frío", "Alpino", "Nórdico", "Tundra / Frío"
    ]
}

df = pd.DataFrame(datos_clima)
df.to_csv("datos/clima_ciudades.csv", index=False)

print("--- DATOS ORIGINALES DE CIUDADES ---")
print(df.head(6))

# 3. Seleccionar variables numéricas para entrenar K-Means
X = df[["Temp_Promedio_C", "Lluvia_Anual_mm"]]

# 4. Estandarizar variables (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# 5. Entrenar modelo K-Means con 3 clústeres
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CIUDADES AGRUPADAS POR EL MODELO ---")
print(df[["Ciudad_ID", "Temp_Promedio_C", "Lluvia_Anual_mm", "Bioma", "Segmento"]])

# 6. Asignar recomendaciones según el comportamiento promedio de cada segmento
resumen_segmentos = df.groupby("Segmento")[["Temp_Promedio_C", "Lluvia_Anual_mm"]].mean()

catalogo_por_perfil = {
    "calido_seco": "Sistemas de captación pluvial ligera, sombra urbana y riego por goteo",
    "calido_lluvioso": "Drenaje pluvial de alta capacidad, techos ventilados y control de humedad",
    "frio_moderado": "Aislamiento térmico reforzado, calefacción eficiente y prevención de heladas"
}

mapa_segmento_recomendacion = {}
for seg_id, fila in resumen_segmentos.iterrows():
    temp = fila["Temp_Promedio_C"]
    lluvia = fila["Lluvia_Anual_mm"]
    if temp >= 20 and lluvia < 500:
        mapa_segmento_recomendacion[seg_id] = catalogo_por_perfil["calido_seco"]
    elif temp >= 20 and lluvia >= 500:
        mapa_segmento_recomendacion[seg_id] = catalogo_por_perfil["calido_lluvioso"]
    else:
        mapa_segmento_recomendacion[seg_id] = catalogo_por_perfil["frio_moderado"]

df["Recomendacion_Climatica"] = df["Segmento"].map(mapa_segmento_recomendacion)

print("\n--- SISTEMA DE RECOMENDACIÓN CLIMÁTICA ACTIVO ---")
for _, fila in df.iterrows():
    print(
        f"Ciudad {fila['Ciudad_ID']} ({fila['Bioma']}, Grupo {fila['Segmento']}) "
        f"-> Recomendar: {fila['Recomendacion_Climatica']}"
    )

# 7. Visualización de clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Lluvia_Anual_mm",
    y="Temp_Promedio_C",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación Climática de Ciudades para Recomendaciones", fontsize=14)
plt.xlabel("Lluvia Anual Promedio (mm)", fontsize=11)
plt.ylabel("Temperatura Promedio (°C)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Alejandra Rivera Valenzuela NC = 0200")