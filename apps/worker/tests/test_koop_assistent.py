import asyncio
from datetime import timedelta

import pytest
from mistralai.workflows import activity
from mistralai.workflows.testing import create_test_worker

from worker.workflows.koop_assistent import (
    Aanbieding,
    AanbiedingAnalyse,
    AanbiedingScore,
    KoopAssistent,
    KoopAssistentInput,
    Kwaliteitsbeoordeling,
    bouw_rapport,
    bereken_scores,
)


def _input() -> KoopAssistentInput:
    return KoopAssistentInput(
        product="Draadloze koptelefoon",
        specificaties="noise cancelling, minimaal 20 uur accu",
        budget=250,
        aanbiedingen=[
            Aanbieding(
                leverancier="TechStore",
                prijs=199,
                levertijd_dagen=2,
                garantie_maanden=24,
                opmerkingen="officieel dealer",
            ),
            Aanbieding(
                leverancier="Goedkooptjes",
                prijs=120,
                levertijd_dagen=21,
                opmerkingen="import uit Azië",
            ),
        ],
    )


def _analyse() -> Kwaliteitsbeoordeling:
    return Kwaliteitsbeoordeling(
        analyses=[
            AanbiedingAnalyse(
                leverancier="TechStore",
                kwaliteitsscore=85,
                kwaliteit_toelichting="Voldoet aan alle specificaties met ruime garantie.",
                risicos=[],
                opvallend=["Officiële dealer"],
            ),
            AanbiedingAnalyse(
                leverancier="Goedkooptjes",
                kwaliteitsscore=40,
                kwaliteit_toelichting="Lage prijs, maar lange levertijd en geen garantievermelding.",
                risicos=["Prijs wijkt sterk af, mogelijk geen origineel product"],
            ),
        ]
    )


@activity(name="beoordeel_kwaliteit", start_to_close_timeout=timedelta(seconds=10))
async def mock_beoordeel_kwaliteit(verzoek: KoopAssistentInput) -> Kwaliteitsbeoordeling:
    return _analyse()


def test_prijsscore_is_hoogst_voor_goedkoopste_aanbieding() -> None:
    scores = bereken_scores(_input().aanbiedingen, _analyse().analyses)

    per_naam = {score.leverancier: score for score in scores}
    assert per_naam["Goedkooptjes"].prijsscore == 100
    assert per_naam["TechStore"].prijsscore == round(100 * 120 / 199)
    assert per_naam["TechStore"].kwaliteitsscore == 85
    assert per_naam["Goedkooptjes"].kwaliteitsscore == 40


def test_totaalscore_weegt_kwaliteit_en_prijs() -> None:
    scores = bereken_scores(_input().aanbiedingen, _analyse().analyses)

    per_naam = {score.leverancier: score for score in scores}
    tech = per_naam["TechStore"]
    assert tech.totaalscore == round(0.6 * 85 + 0.4 * 60)
    assert scores[0].leverancier == "TechStore"
    assert scores[0].totaalscore >= scores[-1].totaalscore


def test_ontbrekende_analyse_krijgt_standaardscore_en_risico() -> None:
    aanbiedingen = _input().aanbiedingen
    scores = bereken_scores(aanbiedingen, [])

    for score in scores:
        assert score.kwaliteitsscore == 50
        assert score.risicos == ["Kwaliteitsanalyse ontbreekt voor deze aanbieding."]


def test_rapport_bevat_tabel_beste_keuze_en_risicos() -> None:
    input_data = _input()
    scores = bereken_scores(input_data.aanbiedingen, _analyse().analyses)

    rapport = bouw_rapport(input_data, scores)

    assert rapport.startswith("# Koopadvies: Draadloze koptelefoon")
    assert "noise cancelling, minimaal 20 uur accu" in rapport
    assert "| Leverancier | Prijs | Kwaliteit | Prijs-score | Totaal |" in rapport
    assert "**Beste keuze: TechStore**" in rapport
    assert "## Risico's en aandachtspunten" in rapport
    assert "mogelijk geen origineel product" in rapport
    assert "## Opvallende punten" in rapport
    assert "Totaalscore = 0.6 × kwaliteit + 0.4 × prijs-score" in rapport


def test_rapport_signaleert_budget_overschrijding() -> None:
    input_data = _input().model_copy(update={"budget": 100})
    scores = bereken_scores(input_data.aanbiedingen, _analyse().analyses)

    rapport = bouw_rapport(input_data, scores)

    assert "Geen enkele aanbieding valt binnen het budget van 100." in rapport


async def test_workflow_geeft_rapport_terug(temporal_env) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[KoopAssistent],
        activities=[mock_beoordeel_kwaliteit],
    ):
        handle = await temporal_env.client.start_workflow(
            "koop_assistent",
            _input(),
            id="test-koop-assistent",
            task_queue="test-task-queue",
            execution_timeout=timedelta(seconds=10),
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)

    structured = result["structuredContent"]
    assert structured["beste_keuze"] == "TechStore"
    rapport = result["content"][0]["text"]
    assert rapport.startswith("# Koopadvies: Draadloze koptelefoon")
    assert "**Beste keuze: TechStore**" in rapport
    score_naam = {score["leverancier"]: score for score in structured["scores"]}
    assert score_naam["Goedkooptjes"]["prijsscore"] == 100


async def test_workflow_weigert_lege_aanbiedingenlijst(temporal_env) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[KoopAssistent],
        activities=[mock_beoordeel_kwaliteit],
    ):
        ongeldig = _input().model_copy(update={"aanbiedingen": []})
        with pytest.raises(Exception):
            handle = await temporal_env.client.start_workflow(
                "koop_assistent",
                ongeldig,
                id="test-koop-assistent-leeg",
                task_queue="test-task-queue",
                execution_timeout=timedelta(seconds=10),
            )
            await asyncio.wait_for(handle.result(), timeout=15)


def test_aanbieding_score_model_rondt_af() -> None:
    aanbiedingen = [Aanbieding(leverancier="A", prijs=99.99), Aanbieding(leverancier="B", prijs=33.33)]
    analyses = [
        AanbiedingAnalyse(leverancier="A", kwaliteitsscore=70, kwaliteit_toelichting="ok"),
        AanbiedingAnalyse(leverancier="B", kwaliteitsscore=65, kwaliteit_toelichting="ok"),
    ]
    scores: list[AanbiedingScore] = bereken_scores(aanbiedingen, analyses)

    per_naam = {score.leverancier: score for score in scores}
    assert per_naam["A"].prijsscore == 33
    assert per_naam["B"].prijsscore == 100
