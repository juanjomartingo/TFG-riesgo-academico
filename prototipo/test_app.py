
import copy
import json

import numpy as np
import pandas as pd
import pytest

import app


@pytest.fixture
def datos_validos():
    return json.loads('{"school": "GP", "sex": "M", "age": 16, "address": "U", "famsize": "GT3", "Pstatus": "T", "Medu": 4, "Fedu": 4, "Mjob": "services", "Fjob": "teacher", "reason": "other", "guardian": "father", "traveltime": 1, "studytime": 3, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no", "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "yes", "famrel": 4, "freetime": 4, "goout": 3, "Dalc": 1, "Walc": 1, "health": 4, "G1": 7}')


def test_configuracion_modelo():
    assert len(app.variables_entrada) == 30
    assert app.variables_entrada == (
        app.modelo.feature_names_in_.tolist()
    )
    assert 0 < app.configuracion["umbral"] < 1


def test_creacion_interfaz():
    assert app.interfaz is not None


def test_entrada_valida(datos_validos):
    assert app.validar_entrada(datos_validos) == []


def test_campo_ausente(datos_validos):
    del datos_validos["school"]

    errores = app.validar_entrada(datos_validos)

    assert any("school: campo ausente" in e for e in errores)


@pytest.mark.parametrize("valor", [None, "", "   ", np.nan])
def test_campo_vacio(datos_validos, valor):
    datos_validos["G1"] = valor

    errores = app.validar_entrada(datos_validos)

    assert any("G1: campo vacío" in e for e in errores)


def test_categoria_incorrecta(datos_validos):
    datos_validos["Mjob"] = "desconocido"

    errores = app.validar_entrada(datos_validos)

    assert any("Mjob:" in e for e in errores)


@pytest.mark.parametrize(
    "variable, valor",
    [
        ("studytime", 8),
        ("Medu", -1),
        ("age", 16.5),
        ("age", 0),
        ("failures", 5),
        ("G1", -1),
        ("G1", 25),
        ("G1", "incorrecto"),
        ("G1", np.inf),
        ("G1", True),
    ]
)
def test_valores_numericos_incorrectos(
    datos_validos, variable, valor
):
    datos_validos[variable] = valor

    errores = app.validar_entrada(datos_validos)

    assert any(
        e.startswith(f"{variable}:")
        for e in errores
    )


@pytest.mark.parametrize("nota", [0, 20])
def test_limites_validos_G1(datos_validos, nota):
    datos_validos["G1"] = nota

    assert app.validar_entrada(datos_validos) == []


@pytest.mark.parametrize("nota", [7, 15])
def test_coherencia_prediccion(datos_validos, nota):
    datos_validos["G1"] = nota

    entrada = pd.DataFrame(
        [datos_validos],
        columns=app.variables_entrada
    )

    probabilidad = float(
        app.modelo.predict_proba(entrada)[0, 1]
    )

    umbral = float(app.configuracion["umbral"])

    resultado = app.predecir(
        *[datos_validos[v] for v in app.variables_entrada]
    )

    mensaje_esperado = (
        "ALERTA DE RIESGO ACADÉMICO"
        if probabilidad >= umbral
        else "SIN ALERTA DE RIESGO ACADÉMICO"
    )

    assert 0 <= probabilidad <= 1
    assert resultado.splitlines()[0] == mensaje_esperado
    assert (
        f"Puntuación estimada: {probabilidad * 100:.2f} %"
        in resultado
    )
    assert f"Umbral de alerta: {umbral:.2f}" in resultado


@pytest.mark.parametrize(
    "desplazamiento, mensaje_esperado",
    [
        (-0.0001, "SIN ALERTA DE RIESGO ACADÉMICO"),
        (0, "ALERTA DE RIESGO ACADÉMICO"),
        (0.0001, "ALERTA DE RIESGO ACADÉMICO"),
    ]
)
def test_frontera_umbral(
    datos_validos, monkeypatch,
    desplazamiento, mensaje_esperado
):
    probabilidad = (
        float(app.configuracion["umbral"])
        + desplazamiento
    )

    monkeypatch.setattr(
        app.modelo,
        "predict_proba",
        lambda entrada: np.array(
            [[1 - probabilidad, probabilidad]]
        )
    )

    resultado = app.predecir(
        *[datos_validos[v] for v in app.variables_entrada]
    )

    assert resultado.splitlines()[0] == mensaje_esperado


def test_rechazo_entrada_incorrecta(datos_validos):
    datos_validos["G1"] = 25

    resultado = app.predecir(
        *[datos_validos[v] for v in app.variables_entrada]
    )

    assert resultado.startswith("Error en los datos:")
    assert "G1:" in resultado


def test_entrada_sin_modificaciones(datos_validos):
    datos_originales = copy.deepcopy(datos_validos)

    app.validar_entrada(datos_validos)

    app.predecir(
        *[datos_validos[v] for v in app.variables_entrada]
    )

    assert datos_validos == datos_originales
