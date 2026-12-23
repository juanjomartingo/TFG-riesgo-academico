# Predicción del riesgo académico mediante aprendizaje automático

Trabajo Fin de Grado · Grado en Ingeniería Informática · UNIR

Desarrollo y evaluación de un prototipo experimental para estimar el riesgo de suspender Matemáticas a partir de datos del conjunto Student Performance de secundaria portuguesa. Se evalúan tres escenarios temporales y referencias simples, con validación cruzada anidada, calibración, selección de umbral, análisis de sensibilidad, comparación estadística e interpretabilidad. Se utiliza S1 tras la primera evaluación como referencia del prototipo; las comparaciones no demuestran una superioridad uniforme sobre las reglas simples de nota.

## Estructura

- `notebooks/TFG_cuaderno_predeposito_v2.ipynb`: cuaderno integrado de experimentación, generación y comprobación del prototipo, con las salidas de la ejecución del 23/12/2026.
- `prototipo/`: aplicación, modelo original serializado, configuración, dependencias, pruebas y Dockerfile.
- `resultados_experimentales/`: resultados originales reproducidos y ampliación del predepósito en `ampliacion_predeposito/`, incluidas las predicciones fuera de pliegue, las métricas y el registro de versiones.
- `.github/workflows/`: automatización de construcción, pruebas y comprobación HTTP.

## Reproducir la experimentación

Datos: Student Performance, UCI Machine Learning Repository, <https://doi.org/10.24432/C5TG7T>. Descargar el archivo original `student-mat.csv` y situarlo en el directorio de trabajo de Colab. No cargar datos personales de alumnado real.

El cuaderno comprueba las versiones, reproduce las particiones, evalúa los modelos y exporta los resultados junto con la aplicación. Python 3.13.18, scikit-learn 1.6.1, pandas 2.2.3, NumPy 2.4.6, SciPy 1.16.3, joblib 1.6.0, matplotlib 3.10.0, XGBoost 3.4.1, Gradio 6.33.1 y pytest 9.2.0 son las versiones registradas durante los experimentos del predepósito. El cálculo completo requiere aproximadamente una hora o más según los recursos disponibles. El registro `pip_freeze_experimentos.txt` documenta el entorno de Colab; no es un fichero de instalación. Para el prototipo se utilizan los requisitos específicos de `prototipo/`. El SHA-256 del CSV original de Matemáticas es `e47f9ee225e1ee6e69b7564e6dac7123e80b8486677fe111f351964cef5dec80`. Ejecutar el cuaderno desde el principio en un entorno compatible; no utilizar los resultados de prueba para elegir el modelo.

## Aplicación

Desde `prototipo/`:

```bash
python -m pip install -r requirements.txt
python app.py
```

La aplicación utiliza seis entradas visibles. Se reconstruyen las 30 columnas esperadas por el pipeline con constantes válidas para las 24 restantes, cuyos coeficientes son nulos. El modelo original no se modifica. La explicación individual muestra contribuciones al logit respecto a un caso ficticio de referencia, no efectos causales ni contribuciones directas en puntos porcentuales. La regla de alerta opera sobre la probabilidad sin redondear.

Introducir solamente **datos ficticios**. Este prototipo no es un sistema validado para decisiones reales sobre estudiantes.

## Pruebas automatizadas

```bash
cd prototipo
python -m pip install -r requirements-dev.txt
python -m pytest test_app.py -v
```

## Docker y CI

Desde la raíz del repositorio:

```bash
docker build -t tfg-riesgo-academico ./prototipo
docker run --rm -p 127.0.0.1:7860:7860 tfg-riesgo-academico
```

URL local: http://127.0.0.1:7860. El flujo de GitHub Actions construye la imagen, ejecuta las pruebas y verifica la respuesta HTTP. Las pruebas deben ejecutarse con las versiones fijadas; no cargar el modelo serializado con versiones incompatibles de scikit-learn.

## Estado de validación del predepósito

Ejecución del 23/12/2026 en Colab: 72 celdas de código con ejecución registrada y sin salidas de error; 19 pruebas y 49 subpruebas superadas en 6,95 s. El formulario reducido reproduce las probabilidades del pipeline completo exactamente en los 395 registros (diferencia máxima 0 y ninguna decisión de alerta distinta). Se conserva el modelo S1 de la entrega 3, con C=0,1, regularización L1 y umbral 0,35. Los 38 CSV de la ampliación de la mañana coinciden byte a byte con los de la ejecución integrada.

El manifiesto SHA-256 corresponde a este paquete de repositorio, que añade el cuaderno ejecutado y actualiza este README después de auditar la exportación de Colab. Los resultados experimentales y los archivos del prototipo se mantienen sin modificaciones.

El flujo de integración continua de GitHub Actions se completó satisfactoriamente el 23 de diciembre de 2026, verificando la construcción de la imagen Docker, la superación de 19 pruebas automatizadas y 49 subpruebas, y la respuesta HTTP del prototipo.
