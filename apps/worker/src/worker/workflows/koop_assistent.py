"""Koop-assistent: beoordeelt aanbiedingen voor één product op prijs/kwaliteit."""

from datetime import timedelta

import mistralai.workflows as workflows
import mistralai.workflows.plugins.mistralai as workflows_mistralai
from mistralai.workflows import activity
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    SystemMessage,
    UserMessage,
    chat_parse_to_model,
)
from pydantic import BaseModel, Field

MODEL = "mistral-medium-latest"
KWALITEITSGEWICHT = 0.6
PRIJSWEIGHT = 0.4
STANDAARD_KWALITEITSSCORE = 50
MAX_AANTAL_AANBIEDINGEN = 10

SYSTEEM_PROMPT = (
    "Je bent een koopassistent die aanbiedingen beoordeelt op kwaliteit. "
    "Beoordeel per aanbieding hoe goed deze past bij het gevraagde product en de "
    "specificaties: houd rekening met de omschrijving, levertijd, garantie en "
    "opmerkingen. Geef alleen een kwaliteitsoordeel; de prijs wordt apart en "
    "objectief verwerkt. Gebruik exact dezelfde leveranciersnaam als in de input. "
    "Noem bij risico's concrete aandachtspunten, zoals een abnormaal lage prijs, "
    "ontbrekende specificaties of onduidelijke leveringsvoorwaarden. Antwoord in "
    "het Nederlands."
)


class Aanbieding(BaseModel):
    leverancier: str
    prijs: float = Field(gt=0, description="Totaalprijs van de aanbieding")
    valuta: str = "EUR"
    levertijd_dagen: int | None = Field(default=None, ge=0)
    garantie_maanden: int | None = Field(default=None, ge=0)
    opmerkingen: str | None = None


class KoopAssistentInput(BaseModel):
    product: str
    specificaties: str | None = None
    budget: float | None = Field(default=None, gt=0)
    aanbiedingen: list[Aanbieding] = Field(min_length=1, max_length=MAX_AANTAL_AANBIEDINGEN)


class AanbiedingAnalyse(BaseModel):
    leverancier: str
    kwaliteitsscore: int = Field(ge=0, le=100)
    kwaliteit_toelichting: str
    risicos: list[str] = Field(default_factory=list)
    opvallend: list[str] = Field(default_factory=list)


class Kwaliteitsbeoordeling(BaseModel):
    analyses: list[AanbiedingAnalyse]


class AanbiedingScore(BaseModel):
    leverancier: str
    prijs: float
    valuta: str
    kwaliteitsscore: int
    prijsscore: int
    totaalscore: int
    kwaliteit_toelichting: str
    risicos: list[str]
    opvallend: list[str]


def _omschrijf_aanbieding(aanbieding: Aanbieding) -> str:
    delen = [f"{aanbieding.leverancier}: {aanbieding.prijs:g} {aanbieding.valuta}"]
    if aanbieding.levertijd_dagen is not None:
        delen.append(f"levertijd {aanbieding.levertijd_dagen} dagen")
    if aanbieding.garantie_maanden is not None:
        delen.append(f"garantie {aanbieding.garantie_maanden} maanden")
    if aanbieding.opmerkingen:
        delen.append(aanbieding.opmerkingen)
    return " - ".join(delen)


def _prijsscore(aanbieding: Aanbieding, laagste_prijzen: dict[str, float]) -> int:
    laagste = laagste_prijzen[aanbieding.valuta.upper()]
    return round(100 * laagste / aanbieding.prijs)


def bereken_scores(aanbiedingen: list[Aanbieding], analyses: list[AanbiedingAnalyse]) -> list[AanbiedingScore]:
    analyses_per_naam = {analyse.leverancier.strip().lower(): analyse for analyse in analyses}
    laagste_prijzen: dict[str, float] = {}
    for aanbieding in aanbiedingen:
        valuta = aanbieding.valuta.upper()
        laagste_prijzen[valuta] = min(laagste_prijzen.get(valuta, aanbieding.prijs), aanbieding.prijs)

    scores = []
    for aanbieding in aanbiedingen:
        analyse = analyses_per_naam.get(aanbieding.leverancier.strip().lower())
        kwaliteitsscore = analyse.kwaliteitsscore if analyse else STANDAARD_KWALITEITSSCORE
        prijsscore = _prijsscore(aanbieding, laagste_prijzen)
        totaalscore = round(KWALITEITSGEWICHT * kwaliteitsscore + PRIJSWEIGHT * prijsscore)
        scores.append(
            AanbiedingScore(
                leverancier=aanbieding.leverancier,
                prijs=aanbieding.prijs,
                valuta=aanbieding.valuta,
                kwaliteitsscore=kwaliteitsscore,
                prijsscore=prijsscore,
                totaalscore=totaalscore,
                kwaliteit_toelichting=analyse.kwaliteit_toelichting if analyse else "Geen analyse ontvangen.",
                risicos=analyse.risicos if analyse else ["Kwaliteitsanalyse ontbreekt voor deze aanbieding."],
                opvallend=analyse.opvallend if analyse else [],
            )
        )
    return sorted(scores, key=lambda score: (-score.totaalscore, score.prijs))


def _vergelijkingstabel(scores: list[AanbiedingScore]) -> list[str]:
    regels = [
        "",
        "| Leverancier | Prijs | Kwaliteit | Prijs-score | Totaal |",
        "|---|---|---|---|---|",
    ]
    for score in scores:
        regels.append(
            f"| {score.leverancier} | {score.prijs:g} {score.valuta} "
            f"| {score.kwaliteitsscore} | {score.prijsscore} | **{score.totaalscore}** |"
        )
    return regels


def bouw_rapport(input_data: KoopAssistentInput, scores: list[AanbiedingScore]) -> str:
    beste = scores[0]
    regels = [f"# Koopadvies: {input_data.product}"]
    if input_data.specificaties:
        regels.append("")
        regels.append(f"Gevraagde specificaties: {input_data.specificaties}")
    if input_data.budget is not None:
        regels.append("")
        binnen_budget = [score for score in scores if score.prijs <= input_data.budget]
        if binnen_budget:
            namen = ", ".join(score.leverancier for score in binnen_budget)
            regels.append(f"Binnen het budget van {input_data.budget:g}: {namen}.")
        else:
            regels.append(
                f"Geen enkele aanbieding valt binnen het budget van {input_data.budget:g}."
            )
    regels.extend(_vergelijkingstabel(scores))
    regels.append("")
    regels.append(
        f"**Beste keuze: {beste.leverancier}** (totaalscore {beste.totaalscore}/100). "
        f"{beste.kwaliteit_toelichting}"
    )
    risicos = [(score.leverancier, risico) for score in scores for risico in score.risicos]
    if risicos:
        regels.append("")
        regels.append("## Risico's en aandachtspunten")
        regels.extend(f"- **{leverancier}**: {risico}" for leverancier, risico in risicos)
    opvallend = [(score.leverancier, punt) for score in scores for punt in score.opvallend]
    if opvallend:
        regels.append("")
        regels.append("## Opvallende punten")
        regels.extend(f"- **{leverancier}**: {punt}" for leverancier, punt in opvallend)
    regels.append("")
    regels.append(
        f"_Totaalscore = {KWALITEITSGEWICHT:g} × kwaliteit + {PRIJSWEIGHT:g} × prijs-score; "
        "de prijs-score is 100 voor de goedkoopste aanbieding in dezelfde valuta._"
    )
    return "\n".join(regels)


@activity(start_to_close_timeout=timedelta(seconds=120))
async def beoordeel_kwaliteit(verzoek: KoopAssistentInput) -> Kwaliteitsbeoordeling:
    aanbiedingen = "\n".join(_omschrijf_aanbieding(aanbieding) for aanbieding in verzoek.aanbiedingen)
    vraag = f"Product: {verzoek.product}\n"
    if verzoek.specificaties:
        vraag += f"Specificaties: {verzoek.specificaties}\n"
    if verzoek.budget is not None:
        vraag += f"Budget: {verzoek.budget:g}\n"
    vraag += f"\nAanbiedingen:\n{aanbiedingen}"

    request = ChatCompletionRequest(
        model=MODEL,
        messages=[
            SystemMessage(content=SYSTEEM_PROMPT),
            UserMessage(content=vraag),
        ],
    )
    return await chat_parse_to_model(Kwaliteitsbeoordeling, request)


@workflows.workflow.define(name="koop_assistent")
class KoopAssistent:
    @workflows.workflow.entrypoint
    async def run(
        self, data: KoopAssistentInput
    ) -> workflows_mistralai.ChatAssistantWorkflowOutput:
        beoordeling = await beoordeel_kwaliteit(data)
        scores = bereken_scores(data.aanbiedingen, beoordeling.analyses)
        rapport = bouw_rapport(data, scores)
        return workflows_mistralai.ChatAssistantWorkflowOutput(
            content=[workflows_mistralai.TextOutput(text=rapport)],
            structuredContent={
                "product": data.product,
                "beste_keuze": scores[0].leverancier,
                "scores": [score.model_dump() for score in scores],
            },
        )
