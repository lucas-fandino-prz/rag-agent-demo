"""
Repro isolée du hang Q12 du golden_dataset_250 (seed 1).

Sortie attendue : une ligne par sous-étape avec timing. La ligne juste avant
le hang t'indique laquelle pend (Chroma similarity_search, ORM filter,
reranker.predict, OpenAI invoke…).

faulthandler dump auto au bout de 60s sans Ctrl+C : on récupère la stack
Python complète du thread bloqué dans stderr, même si Chroma/torch/openai
sont dans un appel C natif. Le script continue d'attendre — relance avec
Ctrl+C une fois la stack imprimée.

Usage :
    source env/bin/activate
    python tests/rag/debug_q12.py
    # ou pour cibler une autre question :
    python tests/rag/debug_q12.py --qid Q398
"""

import argparse
import faulthandler
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "monprojet.settings")

import django
django.setup()

from django.apps import apps
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

DATASET = HERE / "golden_dataset_250.jsonl"


def _t(label, t0):
    print(f"    [{time.perf_counter() - t0:6.2f}s] {label}", flush=True)


def find_question(qid=None, idx=None):
    rows = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    if qid:
        for r in rows:
            if r["id"] == qid:
                return r
        raise SystemExit(f"Question {qid} introuvable")
    return rows[idx - 1]  # 1-indexé pour matcher les logs de l'eval


def step_by_step_retrieval(question, societe_id, devis_id, facture_id, document_ids):
    """Reproduit RAGService.rechercher() en éclatant chaque sous-étape."""
    from core.models import Devis, Facture

    rag = apps.get_app_config("core").rag_service
    t0 = time.perf_counter()

    _t("→ instanciation Chroma…", t0)
    vector_db = Chroma(persist_directory=rag.db_path, embedding_function=rag.embeddings)
    _t("✓ Chroma prêt", t0)

    # On reproduit la logique de scoping de RAG_engine.rechercher().
    if devis_id:
        search_filter = {"$and": [{"societe_id": societe_id}, {"devis_id": devis_id}]}
    elif facture_id:
        search_filter = {"$and": [{"societe_id": societe_id}, {"facture_id": facture_id}]}
    else:
        search_filter = {"societe_id": societe_id}
    _t(f"filtre Chroma : {search_filter}", t0)

    _t("→ similarity_search (k=30)…", t0)
    candidates = vector_db.similarity_search(question, k=30, filter=search_filter)
    _t(f"✓ {len(candidates)} candidats retournés", t0)

    # Apperçu des chunks pour repérer un éventuel chunk pathologique.
    for i, doc in enumerate(candidates[:5]):
        preview = doc.page_content[:120].replace("\n", " ")
        meta = {k: doc.metadata.get(k) for k in ("devis_id", "facture_id", "document_id", "source")}
        print(f"        candidat #{i}  meta={meta}  text={preview!r}", flush=True)

    devis_ids = {d.metadata.get("devis_id") for d in candidates if d.metadata.get("devis_id") is not None}
    facture_ids = {d.metadata.get("facture_id") for d in candidates if d.metadata.get("facture_id") is not None}

    _t(f"→ ORM Devis.filter sur {len(devis_ids)} ids…", t0)
    devis_ok = set(Devis.objects.filter(societe_id=societe_id, pk__in=devis_ids).values_list("pk", flat=True))
    _t(f"✓ {len(devis_ok)} devis autorisés", t0)

    _t(f"→ ORM Facture.filter sur {len(facture_ids)} ids…", t0)
    facture_ok = set(Facture.objects.filter(societe_id=societe_id, pk__in=facture_ids).values_list("pk", flat=True))
    _t(f"✓ {len(facture_ok)} factures autorisées", t0)

    docs_filtres = []
    for doc in candidates:
        d_id = doc.metadata.get("devis_id")
        f_id = doc.metadata.get("facture_id")
        doc_id = doc.metadata.get("document_id")
        if d_id is not None and d_id in devis_ok:
            docs_filtres.append(doc)
        elif f_id is not None and f_id in facture_ok:
            docs_filtres.append(doc)
        elif doc_id is not None and doc_id in set(document_ids or []):
            docs_filtres.append(doc)
    _t(f"✓ post-filtre Python : {len(docs_filtres)} chunks autorisés", t0)

    if not docs_filtres:
        return []

    _t("→ chargement / utilisation reranker (predict)…", t0)
    pairs = [(question, doc.page_content) for doc in docs_filtres]
    scores = rag.reranker.predict(pairs)
    _t(f"✓ reranker scores : min={min(scores):.3f} max={max(scores):.3f}", t0)

    ranked = sorted(zip(docs_filtres, scores), key=lambda p: p[1], reverse=True)
    return [d.page_content for d, _ in ranked[:5]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qid", default=None, help="ID de la question (ex Q398).")
    parser.add_argument("--idx", type=int, default=12, help="Position 1-indexée si --qid absent.")
    parser.add_argument("--range", default=None, help="Rejouer une plage 1-indexée (ex : 1-12) pour reproduire l'état accumulé.")
    parser.add_argument("--skip-gen", action="store_true", help="Ne pas appeler le LLM générateur.")
    args = parser.parse_args()

    # Dump auto de la stack Python toutes les 30s si on est encore vivant —
    # diagnostique les hangs en code natif (torch, chroma, openai).
    faulthandler.enable()
    faulthandler.dump_traceback_later(30, repeat=True)

    rows_all = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.range:
        start, end = (int(x) for x in args.range.split("-"))
        rows = rows_all[start - 1:end]
    else:
        rows = [find_question(qid=args.qid, idx=args.idx)]

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, top_p=0, timeout=30, max_retries=1)

    for pos, row in enumerate(rows, start=(int(args.range.split("-")[0]) if args.range else args.idx)):
        print(f"\n========== [{pos}] {row['id']} ==========", flush=True)
        print(f"Q: {row['question']}", flush=True)

        contexts = step_by_step_retrieval(
            question=row["question"],
            societe_id=row["societe_id"],
            devis_id=row.get("devis_id"),
            facture_id=row.get("facture_id"),
            document_ids=row.get("document_ids"),
        )
        print(f"✓ Retrieval : {len(contexts)} chunk(s)", flush=True)

        if args.skip_gen or not contexts:
            continue

        t0 = time.perf_counter()
        _t("→ invoke OpenAI…", t0)
        try:
            resp = llm.invoke([
                SystemMessage(content="Réponds en une phrase, uniquement à partir des extraits."),
                HumanMessage(content="Extraits :\n" + "\n---\n".join(contexts) + f"\n\nQuestion : {row['question']}"),
            ])
            _t(f"✓ réponse ({len(resp.content)} chars) : {resp.content[:120]}", t0)
        except Exception as e:
            _t(f"⚠️  génération KO : {e}", t0)


if __name__ == "__main__":
    main()
