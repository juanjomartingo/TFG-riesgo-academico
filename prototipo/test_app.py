"""Pruebas reproducibles del formulario de seis entradas (pytest o unittest)."""
import copy
import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import app


class PruebasPrototipo(unittest.TestCase):
    def setUp(self):
        self.datos = dict(G1=7, age=16, failures=0, famrel=4, Fjob="teacher", romantic="yes")

    def salida(self, datos):
        return app.predecir(*[datos[v] for v in app.variables_entrada])

    def test_configuracion_modelo(self):
        self.assertTrue(app.verificar_modelo())
        self.assertEqual(len(app.variables_entrada), 6)
        self.assertEqual(len(app.variables_modelo), 30)
        self.assertEqual(app.configuracion['umbral'], 0.35)

    def test_entrada_valida(self):
        self.assertEqual(app.validar_entrada(self.datos), [])

    def test_ausentes(self):
        for campo in app.variables_entrada:
            with self.subTest(campo=campo):
                d = self.datos.copy(); del d[campo]
                self.assertIn('campo ausente', ' '.join(app.validar_entrada(d)))

    def test_campo_no_admitido(self):
        self.assertIn('campo no admitido', ' '.join(app.validar_entrada({**self.datos, 'school': 'GP'})))

    def test_vacios(self):
        for valor in [None, '', '  ', np.nan]:
            with self.subTest(valor=valor):
                d = {**self.datos, 'G1': valor}
                self.assertIn('campo vacío', ' '.join(app.validar_entrada(d)))

    def test_categorias_incorrectas(self):
        for campo, valor in [('Fjob','desconocido'), ('romantic','tal vez'), ('Fjob',1), ('romantic',True)]:
            with self.subTest(campo=campo, valor=valor):
                self.assertTrue(app.validar_entrada({**self.datos, campo: valor}))

    def test_valores_numericos_incorrectos(self):
        for campo, valor in [
            ('age', 14), ('age', 23), ('age', 16.5), ('age', 0),
            ('failures', -1), ('failures', 4), ('failures', 1.4),
            ('famrel', 0), ('famrel', 6), ('famrel', 2.5),
            ('G1', -1), ('G1', 21), ('G1', 'incorrecto'),
            ('G1', np.inf), ('G1', True), ('age', False),
        ]:
            with self.subTest(campo=campo, valor=valor):
                self.assertTrue(app.validar_entrada({**self.datos, campo: valor}))

    def test_fronteras_validas(self):
        for campo, valores in [('G1',[0, 20, 10.5]),('age',[15,22]),('failures',[0,3]),('famrel',[1,5])]:
            for valor in valores:
                with self.subTest(campo=campo, valor=valor):
                    self.assertEqual(app.validar_entrada({**self.datos,campo:valor}), [])

    def test_todas_las_categorias_validas(self):
        for campo, categorias in app.configuracion['categorias_permitidas'].items():
            for valor in categorias:
                with self.subTest(campo=campo, valor=valor):
                    self.assertEqual(app.validar_entrada({**self.datos,campo:valor}), [])

    def test_entrada_invalida_no_invoca_modelo(self):
        with patch.object(app.modelo, 'predict_proba', side_effect=AssertionError('No debe predecir')):
            salida = self.salida({**self.datos, 'G1': 21})
            self.assertTrue(salida.startswith('Error en los datos:'))

    def test_numero_campos(self):
        self.assertTrue(app.predecir(7, 16).startswith('Error en los datos:'))

    def test_reconstruccion_orden(self):
        entrada = app.reconstruir_entrada(self.datos)
        self.assertEqual(list(entrada.columns), app.variables_modelo)
        self.assertEqual(entrada.shape, (1, 30))

    def test_coherencia_prediccion(self):
        for nota in [7,15]:
            d = {**self.datos, 'G1':nota}
            p = app.modelo.predict_proba(app.reconstruir_entrada(d))[0,1]
            self.assertEqual(self.salida(d).splitlines()[0], app.clasificar_probabilidad(p))
            self.assertIn(f'Probabilidad estimada: {p*100:.0f} %', self.salida(d))

    def test_frontera_umbral_y_redondeo(self):
        for p, esperado in [(0.34999,'SIN ALERTA'),(0.35,'ALERTA'),(0.35001,'ALERTA')]:
            with self.subTest(p=p):
                self.assertTrue(app.clasificar_probabilidad(p).startswith(esperado))

    def test_explicacion_aditiva(self):
        for nota in [7,15]:
            r = app.explicar_prediccion({**self.datos,'G1':nota})
            self.assertEqual(set(r['contribuciones']),set(app.variables_entrada))
            self.assertTrue(math.isclose(r['logit_referencia']+sum(r['contribuciones'].values()),r['logit'],abs_tol=1e-10))

    def test_referencia_explicacion(self):
        r = app.explicar_prediccion(app.configuracion['referencia_explicacion'])
        self.assertTrue(np.allclose(list(r['contribuciones'].values()),0))
        self.assertAlmostEqual(r['probabilidad'],r['probabilidad_referencia'],places=12)

    def test_invariancia_variables_ocultas(self):
        base = app.reconstruir_entrada(self.datos)
        variada = base.copy()
        variada.loc[0, ['school','sex','address','famsize','Pstatus','Medu','Fedu','Mjob','reason','guardian','traveltime','studytime','schoolsup','famsup','paid','activities','nursery','higher','internet','freetime','goout','Dalc','Walc','health']] = [
            'MS','M','R','LE3','A',4,4,'teacher','home','father',4,4,'yes','no','yes','yes','no','no','no',5,5,5,5,5
        ]
        np.testing.assert_allclose(app.modelo.predict_proba(base),app.modelo.predict_proba(variada),rtol=0,atol=1e-12)

    def test_entrada_sin_modificaciones(self):
        anterior=copy.deepcopy(self.datos)
        self.salida(self.datos)
        self.assertEqual(self.datos,anterior)

    @unittest.skipUnless(importlib.util.find_spec('gradio') is not None, 'Gradio no instalado en el entorno de comprobación')
    def test_creacion_interfaz(self):
        import gradio as gr
        self.assertIsInstance(app.crear_interfaz(),gr.Blocks)


if __name__ == '__main__':
    unittest.main()
