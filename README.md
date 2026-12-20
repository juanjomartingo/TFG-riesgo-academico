# Predicción del riesgo académico mediante aprendizaje automático

Trabajo Fin de Grado en Ingeniería Informática — UNIR.

## Descripción

Desarrollo y evaluación de un prototipo para la predicción del riesgo académico en Matemáticas de Educación Secundaria mediante técnicas de aprendizaje automático.

El estudio aborda la comparación de clasificadores, la evaluación de tres escenarios temporales, la optimización de hiperparámetros, la calibración, la selección anidada del umbral de decisión mediante F2 y la interpretabilidad de los modelos. Se incluyen intervalos de confianza mediante bootstrap, el contraste de McNemar, el análisis por subgrupos y la validación entre centros educativos.

## Estructura del repositorio

- `notebooks/`: cuaderno de desarrollo experimental (v3).
- `prototipo/`: aplicación web, modelo serializado, configuración y dependencias.
- `resultados_experimentales/`: tablas y figuras generadas durante la experimentación.

## Conjunto de datos

Student Performance — UCI Machine Learning Repository.

https://doi.org/10.24432/C5TG7T

Para reproducir el cuaderno, descargar `student-mat.csv` del conjunto original y situarlo en el directorio de trabajo.

## Ejecución del prototipo

Desde la carpeta `prototipo`, en un entorno Python compatible, ejecutar:

```bash
pip install -r requirements.txt
python app.py
```

No es necesario repetir el entrenamiento del modelo para utilizar la aplicación.

## Pruebas y ejecución con Docker

Desde `prototipo/`, en un entorno compatible con las versiones de `requirements.txt`:

```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt
python -m pytest test_app.py -v
```

Desde la raíz del repositorio:

```bash
docker build -t tfg-riesgo-academico ./prototipo
docker run --rm -p 127.0.0.1:7860:7860 tfg-riesgo-academico
```

La interfaz está disponible en http://127.0.0.1:7860. El flujo de GitHub Actions permite comprobar la construcción de la imagen, las pruebas automatizadas y la respuesta HTTP del prototipo.

Se recomienda respetar las versiones fijadas en `requirements.txt`, especialmente la de scikit-learn, para cargar el modelo serializado.

## Consideraciones

El prototipo tiene carácter experimental y sus resultados son orientativos. No constituye una herramienta de diagnóstico educativo ni sustituye la valoración profesional del docente.

## Estado del proyecto

TFG en desarrollo, pendiente de predepósito y defensa académica. Los resultados y funcionalidades pueden estar sujetos a modificaciones.
