"""Prototipo experimental S1: seis entradas, pipeline original intacto."""
import json
import math
import os
from numbers import Real
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parent
with (BASE / "configuracion_S1.json").open(encoding="utf-8") as archivo:
    configuracion = json.load(archivo)
modelo = joblib.load(BASE / "modelo_riesgo_S1.joblib")
variables_entrada = configuracion["variables_formulario"]
variables_modelo = configuracion["variables_modelo"]
ETIQUETAS = {
    "G1": "Nota de la primera evaluación (0–20)",
    "age": "Edad (años)",
    "failures": "Suspensos previos (0–3)",
    "famrel": "Calidad de las relaciones familiares (1–5)",
    "Fjob": "Ocupación del padre",
    "romantic": "¿Tiene relación sentimental?",
}
OPCIONES = {
    "Fjob": [("En el hogar", "at_home"), ("Sanidad", "health"),
             ("Otros", "other"), ("Servicios", "services"),
             ("Docencia", "teacher")],
    "romantic": [("No", "no"), ("Sí", "yes")],
}


def verificar_modelo():
    """Falla si la configuración abrevia un pipeline que ya no es equivalente."""
    if list(modelo.feature_names_in_) != variables_modelo:
        raise ValueError("El esquema del pipeline no coincide con la configuración.")
    if set(variables_entrada) & set(configuracion["valores_internos"]):
        raise ValueError("Una entrada visible no puede sustituirse por una constante.")
    if set(variables_modelo) != set(variables_entrada) | set(configuracion["valores_internos"]):
        raise ValueError("La configuración no cubre todas las características del pipeline.")
    pre = modelo.named_steps["preprocesador"]
    if not isinstance(pre.named_transformers_["numericas"], StandardScaler) or not isinstance(
        pre.named_transformers_["categoricas"], OneHotEncoder
    ):
        raise ValueError("Se requiere el preprocesamiento por columnas original.")
    nombres = pre.get_feature_names_out()
    pesos = modelo.named_steps["clasificador"].coef_[0]
    activos = set(nombres[pesos != 0])
    if activos != set(configuracion["caracteristicas_activas"].values()):
        raise ValueError("Los coeficientes activos no corresponden a las seis entradas.")
    if list(modelo.classes_) != [0, 1] or not 0 < float(configuracion["umbral"]) < 1:
        raise ValueError("Clases o umbral incoherentes.")
    return True


verificar_modelo()


def validar_entrada(datos):
    errores = []
    for nombre in datos:
        if nombre not in variables_entrada:
            errores.append(f"{nombre}: campo no admitido.")
    for nombre in variables_entrada:
        etiqueta = ETIQUETAS[nombre]
        if nombre not in datos:
            errores.append(f"{etiqueta}: campo ausente.")
            continue
        valor = datos[nombre]
        if valor is None or (isinstance(valor, str) and not valor.strip()) or (
            isinstance(valor, Real) and not isinstance(valor, (bool, np.bool_)) and math.isnan(float(valor))
        ):
            errores.append(f"{etiqueta}: campo vacío.")
            continue
        if nombre in configuracion["categorias_permitidas"]:
            if not isinstance(valor, str) or valor not in configuracion["categorias_permitidas"][nombre]:
                errores.append(f"{etiqueta}: selección no válida.")
            continue
        regla = configuracion["validacion_numerica"][nombre]
        if isinstance(valor, (bool, np.bool_)) or not isinstance(valor, Real) or not math.isfinite(float(valor)):
            errores.append(f"{etiqueta}: introduce un número válido.")
            continue
        if regla["entero"] and not float(valor).is_integer():
            errores.append(f"{etiqueta}: introduce un número entero.")
            continue
        if not regla["minimo"] <= float(valor) <= regla["maximo"]:
            errores.append(f"{etiqueta}: valor fuera del intervalo permitido.")
    return errores


def reconstruir_entrada(datos):
    errores = validar_entrada(datos)
    if errores:
        raise ValueError("\n".join(errores))
    completa = {**configuracion["valores_internos"], **datos}
    return pd.DataFrame([completa], columns=variables_modelo)


def clasificar_probabilidad(probabilidad):
    return "ALERTA DE RIESGO ACADÉMICO" if probabilidad >= configuracion["umbral"] else "SIN ALERTA DE RIESGO ACADÉMICO"


def explicar_prediccion(datos):
    """Variaciones aditivas del logit respecto a un caso ficticio válido."""
    entrada = reconstruir_entrada(datos)
    referencia = reconstruir_entrada(configuracion["referencia_explicacion"])
    pre = modelo.named_steps["preprocesador"]
    nombres = list(pre.get_feature_names_out())
    pesos = modelo.named_steps["clasificador"].coef_[0]

    def transformar(x):
        z = pre.transform(x)
        return np.asarray(z.toarray() if hasattr(z, "toarray") else z)[0]

    z, z_ref = transformar(entrada), transformar(referencia)
    delta = (z - z_ref) * pesos
    contribuciones = {
        nombre: float(delta[nombres.index(caracteristica)])
        for nombre, caracteristica in configuracion["caracteristicas_activas"].items()
    }
    logit = float(modelo.decision_function(entrada)[0])
    logit_ref = float(modelo.decision_function(referencia)[0])
    if not math.isclose(logit_ref + sum(contribuciones.values()), logit, rel_tol=0, abs_tol=1e-10):
        raise RuntimeError("Descomposición de la predicción incoherente.")
    return {
        "probabilidad": float(modelo.predict_proba(entrada)[0, 1]),
        "probabilidad_referencia": float(modelo.predict_proba(referencia)[0, 1]),
        "logit": logit, "logit_referencia": logit_ref,
        "contribuciones": contribuciones,
    }


def predecir(*valores):
    if len(valores) != len(variables_entrada):
        return "Error en los datos:\nNúmero incorrecto de campos."
    datos = dict(zip(variables_entrada, valores))
    errores = validar_entrada(datos)
    if errores:
        return "Error en los datos:\n" + "\n".join(errores)
    resultado = explicar_prediccion(datos)
    prob = resultado["probabilidad"]
    lineas = [clasificar_probabilidad(prob),
              f"Probabilidad estimada: {prob * 100:.0f} %",
              f"Umbral de alerta: {configuracion['umbral'] * 100:.0f} % (decisión con probabilidad sin redondear)",
              "", f"Probabilidad del caso de referencia ficticio: {resultado['probabilidad_referencia'] * 100:.0f} %",
              "Referencia: nota 10, edad 17, 0 suspensos, relaciones familiares 4, ocupación servicios y relación sentimental sí.",
              "Contribuciones al logit respecto a la referencia (positiva: aumenta; negativa: reduce)."]
    for nombre, valor in sorted(resultado["contribuciones"].items(), key=lambda item: -abs(item[1])):
        lineas.append(f"• {ETIQUETAS[nombre]}: {valor:+.4f}")
    lineas.append("\nLos valores no son puntos porcentuales ni efectos causales. Prototipo experimental: utiliza únicamente casos ficticios. No es un diagnóstico ni una base para decisiones sobre estudiantes.")
    return "\n".join(lineas)


def crear_interfaz():
    import gradio as gr
    with gr.Blocks(analytics_enabled=False) as interfaz:
        gr.Markdown("# Prototipo de predicción del riesgo académico\nMatemáticas · escenario S1, tras la primera evaluación")
        gr.Markdown("**Demostración experimental.** Utiliza únicamente datos ficticios. El resultado orientativo no sustituye el juicio docente ni debe emplearse para tomar decisiones sobre el alumnado.")
        with gr.Row():
            with gr.Column(scale=1):
                campos = {}
                for nombre in variables_entrada:
                    if nombre in OPCIONES:
                        campos[nombre] = gr.Dropdown(choices=OPCIONES[nombre], label=ETIQUETAS[nombre], value=None)
                    else:
                        campos[nombre] = gr.Number(label=ETIQUETAS[nombre], value=None)
                boton = gr.Button("Estimar riesgo", variant="primary")
            with gr.Column(scale=1):
                salida = gr.Textbox(label="Resultado y explicación individual", lines=17, interactive=False)
        boton.click(predecir, inputs=[campos[v] for v in variables_entrada], outputs=salida)
    return interfaz


if __name__ == "__main__":
    crear_interfaz().launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                             server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
                             share=False)
