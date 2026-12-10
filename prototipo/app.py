import json
import joblib
import numpy as np
import pandas as pd
import gradio as gr

# Cargar el modelo entrenado
modelo = joblib.load("modelo_riesgo_S1.joblib")

# Cargar la configuración
with open("configuracion_S1.json", "r", encoding="utf-8") as archivo:
    configuracion = json.load(archivo)

variables_entrada = configuracion["variables"]
categorias_permitidas = configuracion["categorias_permitidas"]


def validar_campos_entrada(datos, variables_requeridas):
    variables_ausentes = [
        variable
        for variable in variables_requeridas
        if variable not in datos
    ]

    variables_vacias = []

    for variable in variables_requeridas:
        if variable not in datos:
            continue

        valor = datos[variable]

        if valor is None:
            variables_vacias.append(variable)
        elif isinstance(valor, str) and valor.strip() == "":
            variables_vacias.append(variable)
        elif isinstance(valor, (int, float, np.integer, np.floating)):
            if pd.isna(valor):
                variables_vacias.append(variable)

    return {
        "variables_ausentes": variables_ausentes,
        "variables_vacias": variables_vacias,
        "entrada_valida": (
            len(variables_ausentes) == 0
            and len(variables_vacias) == 0
        )
    }


def validar_categorias(datos, categorias_permitidas):
    errores = []

    for variable, valores_permitidos in categorias_permitidas.items():
        if variable not in datos:
            continue

        valor = datos[variable]

        if valor is None:
            continue

        if isinstance(valor, str) and valor.strip() == "":
            continue

        if not isinstance(valor, str) or valor not in valores_permitidos:
            errores.append(
                f"{variable}: valor {valor!r} no permitido. "
                f"Valores admitidos: {valores_permitidos}"
            )

    return errores


def validar_ordinales_desde_configuracion(datos, configuracion):
    errores = []

    rangos = configuracion["validacion_numerica"]["rangos_ordinales"]

    for variable, (minimo, maximo) in rangos.items():
        if variable not in datos:
            continue

        valor = datos[variable]

        # Los campos vacíos se comprueban por separado
        if valor is None or (
            isinstance(valor, str) and valor.strip() == ""
        ):
            continue

        if isinstance(valor, (int, float, np.integer, np.floating)):
            if np.isnan(valor):
                continue

        es_valido = (
            not isinstance(valor, (bool, np.bool_))
            and isinstance(valor, (int, float, np.integer, np.floating))
            and np.isfinite(valor)
            and valor == int(valor)
            and minimo <= valor <= maximo
        )

        if not es_valido:
            errores.append(
                f"{variable}: debe ser un entero entre {minimo} y {maximo}."
            )

    return errores


def validar_edad_suspensos_desde_configuracion(datos, configuracion):
    errores = []

    for variable in ["age", "failures"]:
        if variable not in datos:
            continue

        valor = datos[variable]
        if valor is None or (isinstance(valor, str) and not valor.strip()):
            continue

        if isinstance(valor, (int, float, np.integer, np.floating)):
            if np.isnan(valor):
                continue

        regla = configuracion["validacion_numerica"][variable]

        es_numero = (
            not isinstance(valor, (bool, np.bool_))
            and isinstance(valor, (int, float, np.integer, np.floating))
            and np.isfinite(valor)
        )

        if not es_numero or (regla["entero"] and valor != int(valor)):
            errores.append(f"{variable}: debe ser un número entero.")
            continue

        if valor < regla["minimo"] or (
            regla["maximo"] is not None and valor > regla["maximo"]
        ):
            errores.append(f"{variable}: valor fuera del intervalo permitido.")

    return errores


def validar_G1_desde_configuracion(valor, configuracion):
    regla = configuracion["validacion_numerica"]["G1"]

    try:
        if isinstance(valor, (bool, np.bool_)):
            return False

        nota = float(valor)

        return (
            np.isfinite(nota)
            and regla["minimo"] <= nota <= regla["maximo"]
            and (not regla["entero"] or nota.is_integer())
        )
    except (TypeError, ValueError, OverflowError):
        return False


def validar_entrada(datos):
    resultado_campos = validar_campos_entrada(
        datos, configuracion["variables"]
    )

    errores = [
        f"{variable}: campo ausente."
        for variable in resultado_campos["variables_ausentes"]
    ]

    errores += [
        f"{variable}: campo vacío."
        for variable in resultado_campos["variables_vacias"]
    ]

    datos_no_vacios = {
        variable: valor
        for variable, valor in datos.items()
        if variable in configuracion["variables"]
        and variable not in resultado_campos["variables_vacias"]
    }

    errores.extend(
        validar_categorias(
            datos_no_vacios,
            configuracion["categorias_permitidas"]
        )
    )

    errores.extend(
        validar_ordinales_desde_configuracion(
            datos_no_vacios, configuracion
        )
    )

    errores.extend(
        validar_edad_suspensos_desde_configuracion(
            datos_no_vacios, configuracion
        )
    )

    if "G1" in datos_no_vacios:
        if not validar_G1_desde_configuracion(
            datos_no_vacios["G1"], configuracion
        ):
            errores.append("G1: debe ser un número válido entre 0 y 20.")

    return errores


def predecir(*valores):
    datos = dict(zip(variables_entrada, valores))
    errores = validar_entrada(datos)

    if errores:
        return "Error en los datos:\n" + "\n".join(errores)

    entrada = pd.DataFrame([datos], columns=variables_entrada)
    probabilidad = float(modelo.predict_proba(entrada)[0, 1])
    umbral = float(configuracion["umbral"])

    mensaje = (
        "ALERTA DE RIESGO ACADÉMICO"
        if probabilidad >= umbral
        else "SIN ALERTA DE RIESGO ACADÉMICO"
    )

    return (
        f"{mensaje}\n"
        f"Puntuación estimada: {probabilidad * 100:.2f} %\n"
        f"Umbral de alerta: {umbral:.2f}\n"
        "Resultado orientativo, no diagnóstico educativo."
    )


with gr.Blocks() as interfaz:
    gr.Markdown("# Prototipo de riesgo académico en Matemáticas")
    gr.Markdown(
        "**Escenario S1:** predicción tras la primera evaluación. "
        "No introduzcas datos personales identificativos. "
        "El resultado es orientativo y no constituye un diagnóstico."
    )

    campos = {}

    with gr.Accordion("Variables categóricas", open=False):
        for variable in variables_entrada:
            if variable in categorias_permitidas:
                campos[variable] = gr.Dropdown(
                    choices=categorias_permitidas[variable],
                    label=variable
                )

    with gr.Accordion("Variables numéricas", open=True):
        for variable in variables_entrada:
            if variable not in categorias_permitidas:
                campos[variable] = gr.Number(
                    label=variable,
                    precision=0
                )

    boton = gr.Button("Evaluar riesgo académico")
    salida = gr.Textbox(
        label="Resultado",
        lines=6,
        interactive=False
    )

    boton.click(
        fn=predecir,
        inputs=[campos[v] for v in variables_entrada],
        outputs=salida
    )


if __name__ == "__main__":
    interfaz.launch()
