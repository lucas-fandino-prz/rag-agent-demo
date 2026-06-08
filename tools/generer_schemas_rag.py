"""Génère deux PNG représentant la pipeline RAG (indexation + requête).

Usage :
    python3 tools/generer_schemas_rag.py

Sortie :
    docs/rag_pipeline_indexation.png
    docs/rag_pipeline_requete.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# Palette de couleurs du schéma
COLOR_BG = "#FFFFFF"
COLOR_SOURCE = "#D4F265"        # light-green
COLOR_STEP = "#EEF0FF"          # bleu très clair
COLOR_STEP_BORDER = "#5852F2"   # light-purple
COLOR_RAG = "#E6F7F3"           # vert d'eau
COLOR_RAG_BORDER = "#008C73"    # forest-green
COLOR_STORE = "#2D2A8A"         # violet foncé
COLOR_STORE_TEXT = "#FFFFFF"
COLOR_LLM = "#FFF2CC"           # jaune doux (modèles OpenAI)
COLOR_LLM_BORDER = "#B58A00"
COLOR_TEXT = "#1A1A1A"
COLOR_ARROW = "#444444"


def draw_box(ax, x, y, w, h, text,
             face=COLOR_STEP, edge=COLOR_STEP_BORDER,
             text_color=COLOR_TEXT, fontsize=9.5, fontweight="normal",
             rounding=0.02):
    """Dessine une boîte arrondie avec texte centré (UTF-8 OK pour les accents)."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.015,rounding_size={rounding}",
        linewidth=1.4,
        edgecolor=edge,
        facecolor=face,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fontsize, color=text_color, fontweight=fontweight,
        wrap=True,
    )


def arrow(ax, x1, y1, x2, y2, color=COLOR_ARROW, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=14,
        color=color,
        linewidth=lw,
        shrinkA=2, shrinkB=2,
    ))


# ---------------------------------------------------------------------------
# DIAGRAMME 1 — INDEXATION
# ---------------------------------------------------------------------------

def diagramme_indexation(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 16))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 18)
    ax.set_facecolor(COLOR_BG)
    ax.axis("off")

    # Titre
    ax.text(
        6, 17.4, "Pipeline RAG — Flux 1 : Indexation (écriture dans ChromaDB)",
        ha="center", va="center", fontsize=14, fontweight="bold", color=COLOR_TEXT,
    )

    # --- Sources déclencheuses (4 colonnes en haut)
    y_src = 15.6
    h_src = 1.2
    sources = [
        ("Devis validé\n→ vue devis_marquer_signe", 0.4),
        ("Facture émise\n→ vue facture_emettre", 3.4),
        ("PDF libre uploadé\n→ vue chatbot (Mes documents)", 6.4),
        ("Suppression devis/facture\nsignal post_delete → purge", 9.4),
    ]
    for label, x in sources:
        draw_box(ax, x, y_src, 2.4, h_src, label,
                 face=COLOR_SOURCE, edge="#7A9E1F", fontsize=9)

    # Bandeau « Sources déclencheuses »
    ax.text(0.4, y_src + h_src + 0.2, "Sources déclencheuses",
            fontsize=10, fontweight="bold", color="#5A7A0F")

    # --- Async / on_commit
    y_async = 13.7
    draw_box(ax, 2.5, y_async, 7, 1.1,
             "declencher_indexation_async()\n"
             "transaction.on_commit  →  threading.Thread daemon\n"
             "(Docling ≈ 30 s : on ne bloque pas la requête HTTP)",
             face=COLOR_STEP, edge=COLOR_STEP_BORDER, fontsize=9.5)
    # flèches des sources vers async
    for _, x in sources:
        arrow(ax, x + 1.2, y_src, 6, y_async + 1.1)

    # --- Préparation PDF
    y_pdf = 11.9
    draw_box(ax, 2.5, y_pdf, 7, 1.3,
             "Préparation du PDF\n"
             "• Devis    : WeasyPrint → etude_de_cout_devis.html / devis_pdf.html\n"
             "• Facture  : lecture de pdf_file archivé (= PDF reçu client)\n"
             "• PDF libre: fichier brut uploadé",
             fontsize=9.3)
    arrow(ax, 6, y_async, 6, y_pdf + 1.3)

    # --- A. Extraction Docling
    y_a = 10.1
    draw_box(ax, 2.5, y_a, 7, 1.2,
             "A. Extraction Docling\n"
             "DocumentConverter().convert()\n"
             "→ arbre logique (sections, tableaux, listes)",
             fontsize=9.5)
    arrow(ax, 6, y_pdf, 6, y_a + 1.2)

    # --- B. Chunking
    y_b = 8.0
    draw_box(ax, 2.5, y_b, 7, 1.7,
             "B. Chunking structurel — HybridChunker\n"
             "• tokenizer aligné sur l'embedding\n"
             "• max_tokens = 400 (marge sous la fenêtre 512)\n"
             "• chunker.contextualize(chunk) → préfixe les headings parents\n"
             "  (ex. « # Section > ## Lot arrosage > … »)",
             fontsize=9.3)
    arrow(ax, 6, y_a, 6, y_b + 1.7)

    # --- C. Métadonnées
    y_c = 6.0
    draw_box(ax, 2.5, y_c, 7, 1.6,
             "C. Métadonnées injectées sur chaque chunk\n"
             "societe_id  •  devis_id | facture_id | document_id\n"
             "reference / numéro  •  client_nom  •  chunk_index  •  headings\n"
             "source  •  is_valide / is_avoir / statut  •  kind",
             fontsize=9.3)
    arrow(ax, 6, y_b, 6, y_c + 1.6)

    # --- D. Embedding
    y_d = 4.2
    draw_box(ax, 2.5, y_d, 7, 1.3,
             "D. Embedding\n"
             "HuggingFaceEmbeddings\n"
             "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
             face=COLOR_LLM, edge=COLOR_LLM_BORDER, fontsize=9.5)
    arrow(ax, 6, y_c, 6, y_d + 1.3)

    # --- E. Purge + insertion
    y_e = 2.4
    draw_box(ax, 2.5, y_e, 7, 1.3,
             "E. Indexation idempotente\n"
             "vector_db.delete(where={devis_id | facture_id | document_id})\n"
             "puis vector_db.add_documents(chunks)",
             fontsize=9.4)
    arrow(ax, 6, y_d, 6, y_e + 1.3)

    # --- ChromaDB
    draw_box(ax, 3.5, 0.4, 5, 1.4,
             "ChromaDB persistante\n"
             "db_local_chroma/",
             face=COLOR_STORE, edge=COLOR_STORE,
             text_color=COLOR_STORE_TEXT, fontsize=11, fontweight="bold")
    arrow(ax, 6, y_e, 6, 1.8)

    # Légende latérale (notes)
    notes = (
        "Notes :\n"
        "• Seuls les devis validés et les factures émises sont indexés\n"
        "  (les brouillons sont mutables → lus en SQL live).\n"
        "• Le rendu PDF facture utilise le fichier déjà archivé pour\n"
        "  garantir l'identité bit-à-bit avec le document client.\n"
        "• Purge avant insertion = ré-indexation sans doublons."
    )
    ax.text(0.2, 0.2, notes, fontsize=8.2, color="#444",
            ha="left", va="bottom")

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=COLOR_BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# DIAGRAMME 2 — REQUÊTE
# ---------------------------------------------------------------------------

def diagramme_requete(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 18))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 21)
    ax.set_facecolor(COLOR_BG)
    ax.axis("off")

    ax.text(
        7, 20.4, "Pipeline RAG — Flux 2 : Requête (lecture & réponse chatbot)",
        ha="center", va="center", fontsize=14, fontweight="bold", color=COLOR_TEXT,
    )

    # --- Entrées utilisateur
    y_in = 18.6
    h_in = 1.2
    inputs = [
        ("Saisie texte", 0.6),
        ("Micro / audio\n→ chatbot_stt (Whisper)", 5.0),
        ("Upload PDF\n(en session)", 10.2),
    ]
    for label, x in inputs:
        draw_box(ax, x, y_in, 3.2, h_in, label,
                 face=COLOR_SOURCE, edge="#7A9E1F", fontsize=9.5)

    # --- Vue chatbot
    y_view = 16.8
    draw_box(ax, 2, y_view, 10, 1.2,
             "Vue core/views/chatbot.py\n"
             "résout user / société  •  charge session_state\n"
             "(rag_document_ids, historique, pending_photos)",
             fontsize=9.5)
    for _, x in inputs:
        arrow(ax, x + 1.6, y_in, 7, y_view + 1.2)

    # --- Router d'intent
    y_router = 14.9
    draw_box(ax, 2, y_router, 10, 1.4,
             "chatbot_router.route_intent()\n"
             "gpt-4o-mini  +  response_format JSON  +  LRU 512\n"
             "→ 1 à 3 catégories de tools (contourne la limite 128 tools OpenAI)",
             face=COLOR_LLM, edge=COLOR_LLM_BORDER, fontsize=9.5)
    arrow(ax, 7, y_view, 7, y_router + 1.4)

    # --- Orchestrateur
    y_orch = 12.5
    draw_box(ax, 2, y_orch, 10, 1.9,
             "chatbot_orchestrator\n"
             "get_model_config :\n"
             "• message complexe OU PDFs en session  →  gpt-4o\n"
             "• sinon  →  gpt-4o-mini\n"
             "Boucle de tool-calling OpenAI (filtrée RBAC : GESTIONNAIRE_ONLY, FORBIDDEN_FOR)",
             face=COLOR_LLM, edge=COLOR_LLM_BORDER, fontsize=9.5)
    arrow(ax, 7, y_router, 7, y_orch + 1.9)

    # --- Branche : tools SQL vs RAG
    y_branch = 10.6
    draw_box(ax, 0.4, y_branch, 5.6, 1.4,
             "Tools SQL « live »\n"
             "clients, EDC, saisie heures,\n"
             "brouillons devis / factures, etc.",
             face=COLOR_STEP, edge=COLOR_STEP_BORDER, fontsize=9.5)
    draw_box(ax, 8, y_branch, 5.6, 1.4,
             "Tool rechercher_dans_documents\n"
             "→ délègue à RAGService.rechercher()",
             face=COLOR_RAG, edge=COLOR_RAG_BORDER, fontsize=9.5, fontweight="bold")
    arrow(ax, 5, y_orch, 3.2, y_branch + 1.4)
    arrow(ax, 9, y_orch, 10.8, y_branch + 1.4)

    # --- Étapes RAG (4 étapes, colonne droite)
    y_r1 = 8.8
    draw_box(ax, 4.5, y_r1, 9, 1.3,
             "1. Construction du filtre Chroma\n"
             "societe_id (toujours)  +  scope strict si fourni :\n"
             "devis_id  |  facture_id (int OU $in liste)  |  target_document_id",
             face=COLOR_RAG, edge=COLOR_RAG_BORDER, fontsize=9.3)
    arrow(ax, 10.8, y_branch, 9, y_r1 + 1.3)

    y_r2 = 7.0
    draw_box(ax, 4.5, y_r2, 9, 1.3,
             "2. Retrieval bi-encoder — Chroma.similarity_search\n"
             "k = _RERANK_FETCH_K (30)\n"
             "→ pool large de candidats",
             face=COLOR_RAG, edge=COLOR_RAG_BORDER, fontsize=9.3)
    arrow(ax, 9, y_r1, 9, y_r2 + 1.3)

    y_r3 = 5.0
    draw_box(ax, 4.5, y_r3, 9, 1.5,
             "3. Post-filtre Python (garde-fou multi-tenant)\n"
             "• devis_id   ∈ Devis(societe)         via ORM\n"
             "• facture_id ∈ Facture(societe)       via ORM\n"
             "• document_id ∈ allowlist session     (PDFs visibles par le user)\n"
             "Appliqué AVANT le rerank (économie de compute cross-encoder)",
             face=COLOR_RAG, edge=COLOR_RAG_BORDER, fontsize=9.2)
    arrow(ax, 9, y_r2, 9, y_r3 + 1.5)

    y_r4 = 2.9
    draw_box(ax, 4.5, y_r4, 9, 1.6,
             "4. Reranking cross-encoder — BAAI/bge-reranker-v2-m3\n"
             "score(question, chunk) en une passe (≠ deux embeddings comparés)\n"
             "tri décroissant  →  top _FINAL_K (5)\n"
             "ordre relevance conservé (RAGAS context_precision)",
             face=COLOR_LLM, edge=COLOR_LLM_BORDER, fontsize=9.3)
    arrow(ax, 9, y_r3, 9, y_r4 + 1.6)

    # --- Sortie RAG : 5 chunks concaténés
    y_chunks = 1.3
    draw_box(ax, 4.5, y_chunks, 9, 1.2,
             "5 chunks joints par « \\n\\n---\\n\\n »\n"
             "→ renvoyé au LLM comme tool_result",
             face=COLOR_STORE, edge=COLOR_STORE,
             text_color=COLOR_STORE_TEXT, fontsize=9.5, fontweight="bold")
    arrow(ax, 9, y_r4, 9, y_chunks + 1.2)

    # --- Synthèse LLM (côté gauche, alignée avec la sortie SQL)
    y_synth = 5.0
    draw_box(ax, 0.4, y_synth, 3.6, 1.6,
             "Synthèse LLM (2ᵉ appel)\n"
             "gpt-4o  •  max_tokens = 4096\n"
             "si un document est impliqué\n"
             "(le mini paraphrase/tronque)",
             face=COLOR_LLM, edge=COLOR_LLM_BORDER, fontsize=9.2)

    # Flèches : Tools SQL → synthèse, RAG output → synthèse
    arrow(ax, 3.2, y_branch, 2.2, y_synth + 1.6)
    arrow(ax, 4.5, y_chunks + 0.6, 4.0, y_synth + 0.4)

    # --- Pseudo-streaming
    y_stream = 2.9
    draw_box(ax, 0.4, y_stream, 3.6, 1.3,
             "stream_tokens()\n"
             "pseudo-streaming mot par mot\n"
             "(≈ 80 ms entre tokens)",
             fontsize=9.3)
    arrow(ax, 2.2, y_synth, 2.2, y_stream + 1.3)

    # --- Réponse finale
    draw_box(ax, 0.4, 1.0, 3.6, 1.3,
             "Réponse à l'utilisateur",
             face=COLOR_SOURCE, edge="#7A9E1F", fontsize=10.5, fontweight="bold")
    arrow(ax, 2.2, y_stream, 2.2, 2.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=COLOR_BG)
    plt.close(fig)


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = out_dir / "rag_pipeline_indexation.png"
    p2 = out_dir / "rag_pipeline_requete.png"

    diagramme_indexation(p1)
    diagramme_requete(p2)

    print(f"✅ Généré : {p1}")
    print(f"✅ Généré : {p2}")
