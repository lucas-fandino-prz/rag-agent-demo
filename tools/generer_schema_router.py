"""Génère un PNG représentant le router d'intent du chatbot.

Usage :
    python3 tools/generer_schema_router.py

Sortie :
    docs/chatbot_router_intent.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


COLOR_BG = "#FFFFFF"
COLOR_SOURCE = "#D4F265"        # light-green : user input
COLOR_SOURCE_BORDER = "#7A9E1F"
COLOR_STEP = "#EEF0FF"          # bleu très clair : étapes
COLOR_STEP_BORDER = "#5852F2"   # light-purple
COLOR_FORCED = "#FFE9D6"        # orange clair : catégories forcées par session
COLOR_FORCED_BORDER = "#C77418"
COLOR_LLM = "#FFF2CC"           # jaune doux : appel modèle
COLOR_LLM_BORDER = "#B58A00"
COLOR_BYPASS = "#E6F7F3"        # vert d'eau : branche bypass
COLOR_BYPASS_BORDER = "#008C73"
COLOR_OUT = "#2D2A8A"           # violet foncé : sortie vers OpenAI
COLOR_OUT_TEXT = "#FFFFFF"
COLOR_TEXT = "#1A1A1A"
COLOR_ARROW = "#444444"
COLOR_ARROW_ALT = "#008C73"


def draw_box(ax, x, y, w, h, text,
             face=COLOR_STEP, edge=COLOR_STEP_BORDER,
             text_color=COLOR_TEXT, fontsize=9.5, fontweight="normal",
             rounding=0.02):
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


def diagramme_router(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 16))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 18)
    ax.set_facecolor(COLOR_BG)
    ax.axis("off")

    # Titre
    ax.text(
        7, 17.4,
        "Chatbot — Router d'intent : sélection des tools exposés à OpenAI",
        ha="center", va="center", fontsize=14, fontweight="bold", color=COLOR_TEXT,
    )

    # 0 — Message utilisateur
    y_msg = 15.6
    draw_box(ax, 4.5, y_msg, 5, 1.0,
             "Message utilisateur\n(orchestrateur : repondre_au_message)",
             face=COLOR_SOURCE, edge=COLOR_SOURCE_BORDER, fontsize=10, fontweight="bold")

    # 1 — Test bypass (PDF uploadé dans la session)
    y_bypass = 13.8
    draw_box(ax, 0.4, y_bypass, 4.5, 1.5,
             "Bypass routeur\n"
             "Si `has_session_documents` :\n"
             "→ aucun appel au routeur, tous les tools\n"
             "   filtrés par rôle sont exposés\n"
             "(évite que le LLM ignore le RAG sur PDF)",
             face=COLOR_BYPASS, edge=COLOR_BYPASS_BORDER, fontsize=9)
    arrow(ax, 5.5, y_msg, 2.6, y_bypass + 1.5, color=COLOR_ARROW_ALT)

    # 2 — route_intent
    y_route = 13.0
    draw_box(ax, 5.4, y_route, 8.0, 2.3,
             "route_intent(message)\n"
             "1. Normalisation : message.strip().lower()[:300]\n"
             "2. Lookup LRU cache (maxsize = 512)\n"
             "3. Si miss : appel modèle (voir bloc ci-dessous)\n"
             "4. Exception ou JSON invalide → fallback : toutes les catégories",
             fontsize=9.5)
    arrow(ax, 7.5, y_msg, 9.4, y_route + 2.3)

    # 3 — Appel gpt-4o-mini
    y_llm = 10.3
    draw_box(ax, 5.4, y_llm, 8.0, 2.1,
             "Appel gpt-4o-mini (max_tokens = 60, response_format = json_object)\n"
             "Système : « routeur d'intent, sélectionne 1 à 3 catégories\n"
             "parmi cette liste exacte ; JSON pur, liste vide si conversationnel »\n"
             "Sortie attendue : {\"categories\": [\"cat1\", \"cat2\"]}",
             face=COLOR_LLM, edge=COLOR_LLM_BORDER, fontsize=9.3)
    arrow(ax, 9.4, y_route, 9.4, y_llm + 2.1)

    # Catégories disponibles (sous-titre)
    y_cats = 8.5
    draw_box(ax, 5.4, y_cats, 8.0, 1.5,
             "12 catégories métier exposées au routeur\n"
             "chantiers · clients · devis · etudes_de_cout · factures_treso\n"
             "personnel_rh · planning · fournitures_materiel · prestations_prix\n"
             "saisie_heures · notes_taches · config_societe",
             fontsize=9.0)
    arrow(ax, 9.4, y_llm, 9.4, y_cats + 1.5)

    # 4 — Catégories forcées par session (entrée latérale)
    y_forced = 8.8
    draw_box(ax, 0.3, y_forced, 4.7, 3.2,
             "Catégories forcées par session\n"
             "(flux multi-tour en cours côté orchestrateur)\n\n"
             "pending_suppression_client      → clients\n"
             "pending_suppression_personnel   → personnel_rh\n"
             "pending_suppression_etude       → etudes_de_cout\n"
             "pending_download_devis_id       → devis\n"
             "pending_photos                  → notes_taches",
             face=COLOR_FORCED, edge=COLOR_FORCED_BORDER, fontsize=9)

    # 5 — get_tools_for_user (point de convergence)
    y_gtfu = 5.0
    draw_box(ax, 2.2, y_gtfu, 9.6, 2.6,
             "get_tools_for_user(user, intent_categories, force_categories)\n\n"
             "• allowed_cats = intent_categories ∪ force_categories\n"
             "• Tools = catégories autorisées ∪ ALWAYS_INCLUDED\n"
             "  (rechercher_dans_documents, supprimer_document, confirmer_*)\n"
             "• Soustrait GESTIONNAIRE_ONLY si role ≠ gestionnaire,\n"
             "  puis FORBIDDEN_FOR[role] (RBAC)\n"
             "• Plafond dur OpenAI : 128 tools (troncature en gardant ALWAYS_INCLUDED)",
             fontsize=9.3)
    # flèches descendantes des trois branches vers get_tools_for_user
    arrow(ax, 2.6, y_forced, 4.5, y_gtfu + 2.6, color=COLOR_FORCED_BORDER)
    arrow(ax, 9.4, y_cats, 9.4, y_gtfu + 2.6)
    arrow(ax, 2.6, y_bypass, 4.5, y_gtfu + 2.6, color=COLOR_BYPASS_BORDER)

    # 6 — Sortie vers OpenAI
    y_out = 2.4
    draw_box(ax, 3.5, y_out, 7, 1.6,
             "Liste de tool schemas exposée à l'API OpenAI\n"
             "(chat.completions.create — boucle de tool calls de l'orchestrateur)",
             face=COLOR_OUT, edge=COLOR_OUT,
             text_color=COLOR_OUT_TEXT, fontsize=10.5, fontweight="bold")
    arrow(ax, 7, y_gtfu, 7, y_out + 1.6)

    # Notes / légende
    notes = (
        "Notes :\n"
        "• Le routeur n'est qu'un PRÉ-FILTRE : il choisit le sous-ensemble de tools, jamais une réponse.\n"
        "• Cache LRU sur la version normalisée → phrases identiques ne paient pas le micro-appel.\n"
        "• En cas d'échec du micro-appel (timeout, JSON invalide), fallback safe = toutes catégories.\n"
        "• La piste d'optimisation évoquée dans le rapport consiste à court-circuiter ce micro-appel\n"
        "  par une heuristique quand un identifiant non ambigu est détecté (n° devis, nom de personnel)."
    )
    ax.text(0.4, 0.9, notes, fontsize=8.8, color=COLOR_TEXT,
            ha="left", va="top", family="sans-serif")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=COLOR_BG)
    plt.close(fig)
    print(f"Schéma routeur écrit : {output_path}")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    out = project_root / "docs" / "chatbot_router_intent.png"
    diagramme_router(out)


if __name__ == "__main__":
    main()
