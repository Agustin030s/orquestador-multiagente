"""Reglas deterministas del validador y guardrails del supervisor."""
import dataclasses
import unittest

from config import Settings
from state import Contribution, DatosClausula, ResearchFinding, SupervisorDecision, ValidationReport
from supervisor import aplicar_guardrails, decision_forzada, detectar_conflictos
from tests.fakes import RESPUESTA_OK, findings_cn001, resultados_cn001
from validation import answer_id, interpretaciones, reglas_deterministas


def agentes(problemas):
    return {a for a, _ in problemas}


class TestNumeros(unittest.TestCase):
    def test_formatos_argentino_e_ingles(self):
        self.assertEqual(interpretaciones("1.234.567,89"), {1234567.89})
        self.assertEqual(interpretaciones("1,234,567.89"), {1234567.89})
        self.assertEqual(interpretaciones("2,3"), {2.3})
        self.assertEqual(interpretaciones("1.200"), {1200.0, 1.2})  # ambiguo: ambas lecturas


class TestReglasDeterministas(unittest.TestCase):
    def setUp(self):
        self.findings = findings_cn001() + [ResearchFinding(
            contrato_id=None, afirmacion="Inflación mensual CPI: 0.3%", cita_textual="CPI 2026-11: 0.3% mensual",
            fuente="simulado://bls/cpi/2026-11", confianza=0.9, datos=DatosClausula(indice="CPI", inflacion_mensual_pct=0.3))]
        self.results = resultados_cn001()

    def test_respuesta_correcta_pasa(self):
        self.assertEqual(reglas_deterministas(RESPUESTA_OK, self.findings, self.results), [])

    def test_numero_inventado(self):
        p = reglas_deterministas(RESPUESTA_OK + " El ahorro sería USD 99.999 [CN-2026-001 §4].", self.findings, self.results)
        self.assertEqual(agentes(p), {"sintetizador"})
        self.assertIn("99.999", p[0][1])

    def test_contrato_mencionado_sin_cita(self):
        sin_citas = "StreamVista (CN-2026-001) tiene ajuste semestral."
        p = reglas_deterministas(sin_citas, self.findings, self.results)
        self.assertTrue(any("sin cita" in m for _, m in p))

    def test_contrato_sin_hallazgo(self):
        p = reglas_deterministas(RESPUESTA_OK + " CineNova no tiene tope [CN-2026-002 §5].", self.findings, self.results)
        self.assertIn("investigador", agentes(p))

    def test_formato_de_cita_invalido(self):
        p = reglas_deterministas(RESPUESTA_OK + " Ver [contrato 1, cláusula 5].", self.findings, self.results)
        self.assertTrue(any("formato inválido" in m for _, m in p))

    def test_contradiccion_entre_hallazgo_y_analisis(self):
        findings = [f.model_copy(deep=True) for f in self.findings]
        findings[1].datos.tiene_ajuste = False  # el texto dice "sin ajuste"...
        p = reglas_deterministas(RESPUESTA_OK, findings, self.results)  # ...pero se calculó CON ajuste
        self.assertIn("analista", agentes(p))

    def test_contradiccion_entre_hallazgos(self):
        extra = self.findings[1].model_copy(deep=True)
        extra.datos.tiene_ajuste = False
        p = reglas_deterministas(RESPUESTA_OK, self.findings + [extra], self.results)
        self.assertIn("investigador", agentes(p))

    def test_cita_con_varias_secciones_es_valida(self):
        respuesta = RESPUESTA_OK.replace("[CN-2026-001 §4]", "[CN-2026-001 §4, §5]")
        self.assertEqual(reglas_deterministas(respuesta, self.findings, self.results), [])

    def test_respuesta_vacia(self):
        self.assertEqual(agentes(reglas_deterministas("  ", [], [])), {"sintetizador"})


class TestGuardrailsSupervisor(unittest.TestCase):
    settings = dataclasses.replace(Settings(), max_steps=12, max_revisions=2)

    def decidir(self, destino, state):
        return aplicar_guardrails(SupervisorDecision(next_agent=destino, instruction="x", reasoning="r"),
                                  state, self.settings, detectar_conflictos(state))[0].next_agent

    def test_no_finaliza_sin_respuesta_ni_validacion(self):
        self.assertEqual(self.decidir("FINALIZAR", {"research_findings": findings_cn001()}), "sintetizador")
        self.assertEqual(self.decidir("FINALIZAR", {"final_answer": "hola"}), "validador")

    def test_analista_sin_hallazgos_va_al_investigador(self):
        self.assertEqual(self.decidir("analista", {}), "investigador")

    def test_agente_sin_revisiones_no_vuelve(self):
        state = {"contributions": [Contribution(agent="investigador", step=1, summary="s")],
                 "revision_counts": {"investigador": 2}, "research_findings": findings_cn001()}
        self.assertEqual(self.decidir("investigador", state), "sintetizador")

    def test_datos_faltantes_reenvian_al_investigador(self):
        state = {"contributions": [Contribution(agent="investigador", step=1, summary="s"),
                                   Contribution(agent="analista", step=2, summary="s", data={"datos_faltantes": ["CN-2026-008: falta indice"]})],
                 "research_findings": findings_cn001()}
        self.assertEqual(self.decidir("sintetizador", state), "investigador")

    def test_busqueda_vacia_no_se_reintenta(self):
        state = {"contributions": [Contribution(agent="investigador", step=1, summary="nada", data={"sin_resultados": True})]}
        self.assertEqual(self.decidir("investigador", state), "sintetizador")

    def test_paradas_duras(self):
        respuesta = "r"
        aprobada = {"final_answer": respuesta, "validation": ValidationReport(passed=True, answer_id=answer_id(respuesta))}
        self.assertEqual(decision_forzada(aprobada, 3, self.settings)[0].next_agent, "FINALIZAR")
        self.assertEqual(decision_forzada({}, 12, self.settings)[0].next_agent, "sintetizador")
        self.assertEqual(decision_forzada({"final_answer": "r"}, 13, self.settings)[0].next_agent, "FINALIZAR")
        self.assertEqual(decision_forzada({"final_answer": "r"}, 3, self.settings)[0].next_agent, "validador")


if __name__ == "__main__":
    unittest.main()
