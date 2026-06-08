"""
Évaluateur RAGAS — pipeline RAG isolée (sans orchestrateur).

Usage :
    python tests/rag/evaluator.py [--limit N] [--out chemin.json]

Prérequis :
    pip install ragas datasets langchain-openai

    La clé OpenAI est lue depuis le fichier `.env` du projet (chargé par
    settings.py au boot Django). Override possible via `OPENAI_API_KEY`
    côté shell. Voir README.md pour la configuration.

Pipeline évaluée :
    On court-circuite l'orchestrateur (tool routing SQL/RAG, refus hors
    scope, etc.) pour évaluer UNIQUEMENT la chaîne RAG :

        question → RAGService.rechercher → LLM "answer from contexts"

    Le scope Chroma (`devis_id`) est lu directement depuis le dataset,
    comme le ferait l'orchestrateur quand il a déjà résolu l'entité visée.
    L'étape de génération utilise un prompt strict "réponds depuis les
    chunks uniquement" pour que `answer_correctness` reflète la qualité du
    retrieval + grounding, pas la créativité d'un agent.

    Toutes les métriques RAGAS sont calculées sur toutes les lignes.

⚠️ Coût : 1 appel OpenAI par ligne (génération) + appels du juge RAGAS.
"""

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

# Bootstrap Django (l'évaluateur tourne en script standalone mais a besoin
# de l'ORM et de la config pour appeler RAGService).
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "monprojet.settings")

import django
django.setup()

from django.apps import apps

from datasets import Dataset
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)


DEFAULT_DATASET_PATH = HERE / "golden_dataset.jsonl"
RESULTS_DIR = HERE / "results"

JUDGE_LLM = ChatOpenAI(model="gpt-4o-mini", temperature=0)
JUDGE_EMBEDDINGS = OpenAIEmbeddings(model="text-embedding-3-small")
# `top_p=0` + `temperature=0` → décodage strictement déterministe et minimal.
# Réduit drastiquement les hallucinations résiduelles : le modèle ne pioche
# plus dans la longue traîne de tokens "plausibles mais non sourcés".
# `timeout` + `max_retries` faibles : sans bornes, un soft rate-limit ou une
# latence côté OpenAI fait hang l'eval silencieusement jusqu'à ~10 min par
# requête (defaults de l'SDK). On préfère échouer vite et continuer.
GENERATOR_LLM = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    top_p=0,
    timeout=30,
    max_retries=1,
)

# Le prompt est scindé en 2 messages : SYSTEM (consignes) + HUMAN (données).
# Le system message est traité par le LLM comme une consigne plus forte
# qu'un simple bloc en tête de message user — c'est exactement le levier
# qui manque quand on mesure 0.20 de faithfulness avec des consignes
# pourtant présentes mais "noyées" dans le user message.
GENERATION_SYSTEM_PROMPT = """Tu es un assistant qui répond à des questions UNIQUEMENT à partir d'extraits de documents internes qui te sont fournis.

RÈGLES STRICTES — à respecter sans aucune exception :

1. ANCRAGE TOTAL : chaque affirmation de ta réponse doit être TEXTUELLEMENT présente dans les extraits. Tu n'as AUCUNE connaissance externe. Tu n'inventes rien, tu ne complètes rien, tu ne supposes rien.

2. PAS D'INFÉRENCE : tu n'effectues AUCUN calcul, AUCUNE addition, AUCUNE moyenne, AUCUNE déduction logique qui ne soit pas déjà écrite explicitement dans les extraits. Si un chiffre n'est pas écrit, il n'existe pas pour toi.

3. PAS DE REFORMULATION GÉNÉRALISANTE : tu n'utilises pas de termes plus génériques (« beaucoup », « plusieurs », « important ») ni plus précis que ceux des extraits. Reprends le vocabulaire exact des sources.

4. INFO MANQUANTE = REFUS EXPLICITE : si l'information demandée n'est pas explicitement écrite dans les extraits, ta réponse complète doit être EXACTEMENT cette phrase, sans rien ajouter :
   « Information non disponible dans les documents. »

5. FORMAT : réponds en français, en 1 à 2 phrases maximum, factuel et concis. Pas de markdown, pas de crochets, pas de listes à puces, pas de relance ni de question finale.
"""

GENERATION_USER_TEMPLATE = """Extraits :
\"\"\"
{contexts}
\"\"\"

Question : {question}

Réponse (en respectant strictement les règles ci-dessus) :"""

NO_CONTEXT_PLACEHOLDER = "Aucun document trouvé pour cette recherche."
NO_INFO_ANSWER = "Information non disponible dans les documents."


def load_golden_dataset(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _aggregate_score(values):
    """Moyenne NaN-safe d'une liste de scores RAGAS par ligne."""
    if not isinstance(values, list):
        return values
    cleaned = [
        v for v in values
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    ]
    if not cleaned:
        return float("nan")
    return sum(cleaned) / len(cleaned)


def split_contexts(raw: str) -> list[str]:
    # RAGService.rechercher() concatène les chunks avec ce séparateur ;
    # on inverse pour récupérer la liste attendue par RAGAS.
    if not raw or raw.startswith("Aucun document"):
        return []
    return [chunk.strip() for chunk in raw.split("\n\n---\n\n") if chunk.strip()]


def _generate_answer(question: str, contexts: list[str]) -> str:
    """Réponse ancrée dans les chunks. Pas de chunks → réponse "non trouvé"
    sans appel LLM (économie + déterminisme).

    Envoie deux messages distincts (system + human) plutôt qu'un seul user
    message : les LLMs accordent un poids hiérarchique plus élevé au system
    prompt → règles strictes mieux respectées (gain mesurable sur la
    faithfulness RAGAS).
    """
    if not contexts:
        return NO_INFO_ANSWER
    user_content = GENERATION_USER_TEMPLATE.format(
        contexts="\n\n---\n\n".join(contexts),
        question=question,
    )
    resp = GENERATOR_LLM.invoke([
        SystemMessage(content=GENERATION_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ])
    return (resp.content or "").strip() or NO_INFO_ANSWER


def run_pipeline(rows: list[dict]) -> Dataset:
    """Pour chaque question : rechercher → générer → empaqueter pour RAGAS.

    On lit `devis_id` / `facture_id` depuis le dataset pour scoper Chroma
    comme le ferait l'orchestrateur après résolution de l'entité. Sans scope
    (agrégations, hors scope), on tombe sur le scope société large — c'est
    exactement ce que fait le RAG en prod sur ces cas.
    """
    rag_service = apps.get_app_config("core").rag_service
    questions, answers, contexts_list, ground_truths = [], [], [], []

    for idx, row in enumerate(rows, start=1):
        societe_id = row.get("societe_id")
        if societe_id is None:
            raise ValueError(f"Question {row.get('id')} : 'societe_id' manquant")

        # Traces granulaires avec flush=True : sans elles, un hang dans
        # rechercher() ou _generate_answer() est indiscernable d'un crash
        # silencieux. Avec, on voit exactement à quelle étape ça bloque.
        print(f"  [{idx:>3}/{len(rows)}] {row.get('id')} → retrieval…", flush=True)

        try:
            raw = rag_service.rechercher(
                question=row["question"],
                societe_id=societe_id,
                devis_id=row.get("devis_id"),
                facture_id=row.get("facture_id"),
                document_ids=row.get("document_ids"),
            )
        except Exception as exc:
            # On veut voir l'échec dans le rapport, pas tuer le run.
            raw = NO_CONTEXT_PLACEHOLDER
            print(f"⚠️  {row.get('id')} : RAG a planté ({exc})", flush=True)

        contexts = split_contexts(raw)
        print(f"      → {len(contexts)} chunk(s), génération…", flush=True)

        try:
            answer = _generate_answer(row["question"], contexts)
        except Exception as exc:
            # Idem : un timeout/erreur OpenAI sur une question ne doit pas
            # tuer tout le run. On note l'échec et on continue avec une
            # réponse "info manquante" — RAGAS la pénalisera comme prévu.
            answer = NO_INFO_ANSWER
            print(f"⚠️  {row.get('id')} : génération a planté ({exc})", flush=True)

        questions.append(row["question"])
        answers.append(answer)
        # RAGAS exige une liste non vide pour `contexts`.
        contexts_list.append(contexts or [""])
        ground_truths.append(row["ground_truth"])

        print(f"      ✓ done", flush=True)

    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })


def main():
    parser = argparse.ArgumentParser(
        description="Évaluation RAGAS de la pipeline RAG (sans orchestrateur).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH,
                        help=f"Chemin du golden dataset .jsonl (défaut : {DEFAULT_DATASET_PATH.name}).")
    parser.add_argument("--limit", type=int, default=None,
                        help="N'évaluer que les N premières questions du dataset.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Chemin de sortie du JSON de résultats.")
    parser.add_argument(
        "--categories",
        type=str,
        default=None,
        help=(
            "Liste séparée par des virgules des catégories à conserver "
            "(ex : factuel_simple,comparaison). Sans valeur = toutes. "
            "Les catégories `agregation`, `hors_scope`, `ambigu` ne sont pas "
            "RAG-évaluables (elles requièrent le routing orchestrateur) et "
            "tirent la moyenne vers le bas en mode pure-RAG."
        ),
    )
    args = parser.parse_args()

    if not args.dataset.exists():
        parser.error(f"Dataset introuvable : {args.dataset}")

    print(f"Dataset : {args.dataset}")
    rows = load_golden_dataset(args.dataset)

    if args.categories:
        wanted = {c.strip() for c in args.categories.split(",") if c.strip()}
        before = len(rows)
        rows = [r for r in rows if r.get("category") in wanted]
        print(f"Filtré par catégories {sorted(wanted)} : {before} → {len(rows)} lignes.")

    if args.limit:
        rows = rows[:args.limit]

    print(f"Évaluation RAG pure sur {len(rows)} questions…")
    dataset = run_pipeline(rows)

    metrics = [
        answer_relevancy,
        answer_correctness,
        faithfulness,
        context_precision,
        context_recall,
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=JUDGE_LLM,
        embeddings=JUDGE_EMBEDDINGS,
    )

    # `_scores_dict` renvoie {metric: [score_par_ligne, ...]}. On agrège
    # avec une moyenne NaN-safe : RAGAS peut renvoyer NaN sur une ligne
    # quand le juge échoue, et `:.4f` plante sur la liste.
    per_row_scores = dict(result._scores_dict)
    merged_scores = {name: _aggregate_score(vals) for name, vals in per_row_scores.items()}

    print("\n=== Scores RAGAS ===")
    for name, value in merged_scores.items():
        if isinstance(value, float) and not math.isnan(value):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: N/A (aucune ligne notable)")

    RESULTS_DIR.mkdir(exist_ok=True)
    out_path = args.out or RESULTS_DIR / f"eval_{datetime.now():%Y-%m-%d_%H%M}.json"
    details = result.to_pandas().to_dict(orient="records")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": datetime.now().isoformat(),
                "n_questions": len(rows),
                "scores": merged_scores,
                "details": details,
            },
            f,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    print(f"\nRésultats sauvegardés : {out_path}")


if __name__ == "__main__":
    main()
