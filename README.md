# Modelo Predictivo de Riesgo Crediticio (Credit Scoring)

Proyecto de portafolio orientado al análisis de **Probabilidad de Default (PD)** sobre una cartera de 32,409 créditos utilizando Python y Scikit-learn.

## Objetivo
Predecir si un cliente caerá en mora (`loan_status = 1`) o cumplirá con su pago (`loan_status = 0`), comparando un modelo econométrico clásico (**Regresión Logística**) frente a un modelo de ensamble (**Random Forest**).

## Metodología
1. **Codificación:** *One-Hot Encoding* (`drop_first=True`) para evitar multicolinealidad perfecta.
2. **Partición estratificada:** División 80% entrenamiento (25,927) / 20% prueba (6,482) manteniendo la proporción real de morosos.
3. **Limpieza sin fuga de datos (*data leakage*):** Imputación de valores nulos en `person_emp_length` y `loan_int_rate` con la mediana calculada exclusivamente en entrenamiento.
4. **Escalado:** Estandarización Z-score (`StandardScaler`) aplicada para la Regresión Logística.

## Resultados de Desempeño
| Modelo | ROC-AUC | Gini (2 × AUC - 1) |
| :--- | :---: | :---: |
| Regresión Logística | 0.8643 | 0.7286 |
| **Random Forest (200 árboles)** | **0.9315** | **0.8630** |

### Curva ROC Comparativa
![Curva ROC](curva_roc.png)

### Principales *Drivers* de Mora
![Top 10 Variables](top_10_variables.png)

## Interpretación Econométrica (Regresión Logística)
A partir de los coeficientes estandarizados (**β**) con un intercepto de **-1.9164**, los factores que más elevan la probabilidad de mora son:
* **`loan_percent_income` (β = +1.4463):** principal predictor del esfuerzo financiero.
* **`loan_grade_D` (β = +0.7917)** y **`loan_grade_E` (β = +0.4756)** frente al grupo base (Grado A).
* **`person_home_ownership_RENT` (β = +0.4090)** frente a vivienda hipotecada (`MORTGAGE`).

Por el contrario, destacan como factores protectores **`person_home_ownership_OWN` (β = -0.4718)** y **`loan_amnt` (β = -0.6950)** (a igualdad de ratio cuota/ingreso).

## Conclusiones clave
* **Capacidad de pago:** `loan_percent_income` (22.19%), `person_income` (14.87%) y `loan_amnt` (7.76%) concentran cerca del 45% del poder predictivo en Random Forest.
* **Precio del riesgo:** La tasa de interés (`loan_int_rate`, 12.47%) es el tercer predictor más relevante.
* **Validación individual:** Ambos modelos estimaron consistentemente una baja PD (6.82% Logística / 6.50% Random Forest) para un cliente de prueba que efectivamente cumplió con el pago (`0`).
