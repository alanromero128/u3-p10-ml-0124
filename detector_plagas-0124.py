import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("Alan  NC=0124")
os.makedirs("datos-0777", exist_ok=True)
np.random.seed(42)

# Ejercicio No 50: Detección de plagas en invernadero por sensores ambientales
datos_plagas = {
    "Nave_ID": [f"INV-{i:03d}" for i in range(1, 13)],
    "Humedad_Relativa_Pct": [58, 62, 92, 95, 60, 56, 64, 59, 93, 96, 90, 94],
    "Mordeduras_Hoja_Prom": [0, 1, 14, 18, 0, 0, 1, 0, 15, 19, 12, 16],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Sano, 1=Brote Plaga, -1=Sin etiquetar
}

df = pd.DataFrame(datos_plagas)
df.to_csv("datos-0777/plagas_invernadero-0124.csv", index=False)

print("--- RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({
    -1: "Sin Etiquetar (-1)",
    0: "Sano (0)",
    1: "Brote Plaga (1)"
}))
print("--------------------------------------------------------------------------------------")

X = df[["Humedad_Relativa_Pct", "Mordeduras_Hoja_Prom"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
print("--------------------------------------------------------------------------------------")

# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando los 4 datos etiquetados y los 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({
    0: "Sano",
    1: "BROTE PLAGA DETECTADO"
})

print("\n--- RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df[["Nave_ID", "Humedad_Relativa_Pct", "Mordeduras_Hoja_Prom", "Etiqueta", "Estado_Final"]])
print("\nConteo por estado final:")
print(df["Estado_Final"].value_counts())
print("\nNaves descubiertas automáticamente:")
print(df[df["Etiqueta"] == -1][["Nave_ID", "Humedad_Relativa_Pct", "Mordeduras_Hoja_Prom", "Estado_Final"]])
print("--------------------------------------------------------------------------------------")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que se conocía al principio
sns.scatterplot(
    data=df,
    x="Humedad_Relativa_Pct",
    y="Mordeduras_Hoja_Prom",
    hue="Etiqueta",
    palette={-1: "lightgray", 0: "forestgreen", 1: "crimson"},
    s=120,
    ax=axes[0]
)
for _, fila in df.iterrows():
    axes[0].annotate(
        fila["Nave_ID"],
        (fila["Humedad_Relativa_Pct"], fila["Mordeduras_Hoja_Prom"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8
    )
axes[0].set_title("1. Datos Iniciales (8 Naves Sin Etiquetar en Gris)")
axes[0].set_xlabel("Humedad Relativa (%)")
axes[0].set_ylabel("Mordeduras por Hoja (Promedio)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df,
    x="Humedad_Relativa_Pct",
    y="Mordeduras_Hoja_Prom",
    hue="Estado_Final",
    palette={"Sano": "forestgreen", "BROTE PLAGA DETECTADO": "crimson"},
    s=120,
    ax=axes[1]
)
for _, fila in df.iterrows():
    axes[1].annotate(
        fila["Nave_ID"],
        (fila["Humedad_Relativa_Pct"], fila["Mordeduras_Hoja_Prom"]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8
    )
axes[1].set_title("2. Resultado Semisupervisado (Etiquetas Propagadas)")
axes[1].set_xlabel("Humedad Relativa (%)")
axes[1].set_ylabel("Mordeduras por Hoja (Promedio)")

plt.tight_layout()
plt.show()
print("Alan  NC = 0124")