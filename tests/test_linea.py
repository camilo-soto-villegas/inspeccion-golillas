from dataclasses import replace

from golillas.linea import Parametros, Pieza, prob_expulsion, simular


def vision_perfecta(p, rng):
    return p.mala, 30.0


def test_con_vision_perfecta_y_encoder_se_retiran_todas_las_malas():
    sim = simular(Parametros(v0=300, p_mala=0.3), "encoder+sensor", vision_perfecta, duracion=20, semilla=1)
    r = sim.resumen()
    assert r["malas"] > 10
    assert r["malas_retiradas"] == 1.0
    assert r["buenas_retiradas"] <= 0.02


def test_el_temporizador_falla_cuando_la_cinta_cambia_de_velocidad():
    par = Parametros(v0=500, p_mala=0.3, oscilacion=0.15)
    t = simular(par, "temporizador", vision_perfecta, duracion=30, semilla=2).resumen()
    e = simular(par, "encoder+sensor", vision_perfecta, duracion=30, semilla=2).resumen()
    assert e["malas_retiradas"] > t["malas_retiradas"]


# --- #23: simulación por eventos y física del soplador -------------------------------------------------------

def _dos_piezas(separacion=5.0):
    """Una mala adelante y una buena detrás, a `separacion` mm (centro a centro), sin resbalar."""
    return [Pieza(-60.0, True, 0.0), Pieza(-60.0 - separacion, False, 0.0)]


def _par_quieto():
    return Parametros(v0=300, resbale=(0.0, 0.0), oscilacion=0.0, ruido_v=0.0)


def test_la_buena_pegada_detras_de_una_mala_sale_arrastrada():
    """Regresión del #23: con el motor viejo la buena de atrás tenía t_foto = nan al soplar y se salvaba."""
    sim = simular(_par_quieto(), "encoder+sensor", vision_perfecta, duracion=5, semilla=3, piezas=_dos_piezas())
    mala, buena = sim.piezas
    assert mala.retirada and buena.retirada
    assert sim.resumen()["buenas_arrastradas"] == 1.0


def test_el_motor_secuencial_viejo_no_arrastra_a_la_buena():
    """La misma prueba con el simulador anterior FALLA: es el error lógico que reporta el #23."""
    sim = simular(_par_quieto(), "encoder+sensor", vision_perfecta, duracion=5, semilla=3, piezas=_dos_piezas(),
                  motor="secuencial")
    mala, buena = sim.piezas
    assert mala.retirada and not buena.retirada


def test_la_buena_a_mas_de_un_chorro_de_distancia_no_se_arrastra():
    sim = simular(_par_quieto(), "encoder+sensor", vision_perfecta, duracion=5, semilla=3, piezas=_dos_piezas(40))
    mala, buena = sim.piezas
    assert mala.retirada and not buena.retirada


def test_con_un_chorro_ancho_el_motor_de_eventos_arrastra_mas_buenas_que_el_viejo():
    par = Parametros(v0=300, p_mala=0.3, medio_ancho_soplo=60.0)  # chorro ancho: llega a la vecina
    nuevo = simular(par, "encoder+sensor", vision_perfecta, duracion=30, semilla=4).resumen()
    viejo = simular(par, "encoder+sensor", vision_perfecta, duracion=30, semilla=4, motor="secuencial").resumen()
    assert nuevo["buenas_arrastradas"] > viejo["buenas_arrastradas"]
    assert nuevo["malas_retiradas"] == viejo["malas_retiradas"] == 1.0


def test_con_piezas_separadas_los_dos_motores_coinciden():
    par = Parametros(v0=300, p_mala=0.3, hueco_min=60.0)
    a = simular(par, "encoder", vision_perfecta, duracion=20, semilla=5).resumen()
    b = simular(par, "encoder", vision_perfecta, duracion=20, semilla=5, motor="secuencial").resumen()
    assert a == b


def test_el_escalon_del_chorro_y_su_borde_suave():
    par = Parametros()
    assert list(prob_expulsion(par, [0, 7, 7.1, 20])) == [1.0, 1.0, 0.0, 0.0]
    suave = Parametros(borde_soplo=2.0, p_soplo_max=0.9)
    p = prob_expulsion(suave, [0, 7, 30])
    assert p[0] > 0.85 and abs(p[1] - 0.45) < 1e-9 and p[2] < 1e-4


def test_una_valvula_lenta_y_variable_deja_pasar_malas():
    ideal = simular(_par_quieto(), "encoder", vision_perfecta, duracion=60, semilla=6).resumen()
    mala = Parametros(v0=300, resbale=(0.0, 0.0), oscilacion=0.0, ruido_v=0.0, sigma_valvula=0.02)
    lenta = simular(mala, "encoder", vision_perfecta, duracion=60, semilla=6).resumen()
    assert ideal["malas_retiradas"] == 1.0
    assert lenta["malas_retiradas"] < ideal["malas_retiradas"]


def test_el_sensor_de_confirmacion_avisa_de_las_expulsiones_fallidas():
    par = Parametros(v0=300, p_soplo_max=0.5, resbale=(0.0, 0.0), oscilacion=0.0, ruido_v=0.0)
    r = simular(par, "encoder", vision_perfecta, duracion=60, semilla=7).resumen()
    assert 0.2 < r["malas_pasan"] < 0.8
    assert r["malas_pasan_avisadas"] == r["malas_pasan"]  # sensor perfecto
    ciego = simular(replace(par, p_sensor_confirma=0.0), "encoder", vision_perfecta, duracion=60, semilla=7)
    assert ciego.resumen()["malas_pasan_avisadas"] == 0.0


def test_la_perdida_de_pulsos_del_encoder_atrasa_el_soplo():
    base = simular(_par_quieto(), "encoder", vision_perfecta, duracion=30, semilla=8)
    con_perdida = simular(replace(_par_quieto(), perdida_pulsos=0.01), "encoder", vision_perfecta, duracion=30,
                          semilla=8)
    # 1 % de 250 mm son 2,5 mm: el soplo cae ese tanto más tarde y aún acierta; con 10 % ya no
    assert con_perdida.resumen()["malas_retiradas"] == 1.0
    peor = simular(replace(_par_quieto(), perdida_pulsos=0.10), "encoder", vision_perfecta, duracion=30, semilla=8)
    assert base.resumen()["malas_retiradas"] == 1.0 and peor.resumen()["malas_retiradas"] < 0.2


def test_mas_trabajadores_reducen_las_decisiones_tardias():
    def lenta(p, rng):
        return p.mala, 1500.0

    par = Parametros(v0=100, p_mala=0.3)
    uno = simular(par, "encoder", lenta, duracion=40, semilla=9).resumen()
    seis = simular(replace(par, trabajadores=6), "encoder", lenta, duracion=40, semilla=9).resumen()
    assert uno["malas_tarde"] > seis["malas_tarde"]
