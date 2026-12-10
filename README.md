# Predicción del riesgo académico mediante aprendizaje automático

Trabajo Fin de Grado en Ingeniería Informática — UNIR.

## Descripción

Desarrollo y evaluación de un prototipo para la predicción del riesgo académico en Matemáticas de Educación Secundaria mediante técnicas de aprendizaje automático.

El estudio aborda la comparación de clasificadores, la evaluación de tres escenarios temporales, la optimización de hiperparámetros, la calibración, la selección del umbral de decisión y la interpretabilidad de los modelos.

## Estructura del repositorio

- `notebooks/`: cuaderno de desarrollo experimental.
- `prototipo/`: aplicación web, modelo serializado, configuración y dependencias.
- `resultados_experimentales/`: tablas y figuras generadas durante la experimentación.

## Conjunto de datos

Student Performance — UCI Machine Learning Repository.

https://doi.org/10.24432/C5TG7T

## Ejecución del prototipo

Desde la carpeta `prototipo`, en un entorno Python compatible, ejecutar:

```bash
pip install -r requirements.txt
python app.py
```

No es necesario repetir el entrenamiento del modelo para utilizar la aplicación.

## Consideraciones

El prototipo tiene carácter experimental y sus resultados son orientativos. No constituye una herramienta de diagnóstico educativo ni sustituye la valoración profesional del docente.

## Estado del proyecto

Versión provisional correspondiente al borrador del Trabajo Fin de Grado. Pendiente de revisión académica y actualización definitiva.
