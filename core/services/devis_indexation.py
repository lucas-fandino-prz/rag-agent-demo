# core/services/devis_indexation.py
# ============================================================
# Indexation RAG des devis VALIDÉS uniquement.
#
# Pourquoi seulement les devis validés ?
# Un devis en brouillon est mutable : ses lignes, ses prix, sa
# TVA peuvent changer à tout moment. Indexer un brouillon = vivre
# avec un index stale dès la prochaine modif → hallucinations.
# Le chatbot lit donc les brouillons via `get_details_contenu_devis`
# (SQL live, jamais stale).
#
# Un devis validé (Devis.valide=True, date_validation posée) est
# contractuel et figé. À ce moment-là il devient l'équivalent d'un
# PDF uploadé : artefact stable, profil parfait pour le RAG.
#
# L'indexation utilise le PDF WeasyPrint réel — celui que le client
# a reçu — pour garantir zéro divergence entre l'index et le document
# de référence. On ne reconstruit PAS le contenu côté Python (c'est
# précisément ce qui faisait halluciner l'ancien `indexer_depuis_orm`).
# ============================================================

import logging
import os
import tempfile
import threading
from decimal import Decimal

from django.apps import apps
from django.db import transaction
from django.template.loader import render_to_string

from core.models import Devis

logger = logging.getLogger(__name__)


def _render_devis_pdf_bytes(devis: Devis, base_url: str = "") -> bytes:
    """Rend le PDF d'un devis en bytes — sans dépendance à un objet request.

    Reproduit fidèlement les deux pipelines existants :
    - devis lié à une étude → template `etude_de_cout_devis.html` avec les
      prestations enrichies (override, marge, TVA, catégorie). Source de
      vérité = méthodes `EtudeDeCoutPrestation.get_prestation_*`.
    - devis plat → template `devis_pdf.html` avec DevisItem.

    `base_url` sert à résoudre les ressources relatives (logo, CSS). Pour
    l'indexation RAG on n'a besoin que du texte extrait par Docling, donc
    `base_url=""` est acceptable même si certains visuels manquent.
    """
    # Imports locaux : (1) éviter le cycle services → views → services,
    # (2) ne pas charger weasyprint au boot Django via le signal — lib
    # native lourde, on la garde optionnelle au démarrage.
    import weasyprint
    from core.views.etude_de_cout import group_prestations_by_category

    entreprise = devis.societe

    if devis.etude_id:
        edc = devis.etude
        prestations_data = []
        total_ht_global = Decimal("0.00")
        total_tva_global = Decimal("0.00")
        total_ttc_global = Decimal("0.00")
        tva_dict = {}

        for ecp in edc.etude_prestations.select_related(
            "prestation", "categorie", "taxe"
        ).all():
            if not ecp.prestation:
                continue
            line_ht = ecp.get_prestation_ht_total()
            tva_percent = ecp.get_prestation_tva_percent()
            line_tva = ecp.get_prestation_tva_amount()
            line_ttc = ecp.get_prestation_ttc_total()
            total_ht_global += line_ht
            total_tva_global += line_tva
            total_ttc_global += line_ttc
            tva_dict.setdefault(tva_percent, Decimal("0.00"))
            tva_dict[tva_percent] += line_tva
            prestations_data.append({
                "prestation": ecp.prestation,
                "quantite": ecp.quantite or Decimal("1"),
                "pu_ht": ecp.get_prestation_ht_unitaire(),
                "line_ht": line_ht,
                "tva_percent": tva_percent,
                "line_ttc": line_ttc,
            })

        context = {
            "etude": edc,
            "edc": edc,
            "entreprise": entreprise,
            "societe": entreprise,
            "devis": devis,
            "date_generation": (
                devis.date_validation.date()
                if devis.date_validation else devis.date_creation
            ),
            "prestations_data": prestations_data,
            "prestations_grouped": group_prestations_by_category(edc),
            "total_ht_global": total_ht_global,
            "total_tva_global": total_tva_global,
            "total_ttc_global": total_ttc_global,
            "tva_dict": tva_dict,
        }
        html_string = render_to_string("core/etude_de_cout_devis.html", context)
    else:
        html_string = render_to_string(
            "core/devis_pdf.html",
            {"devis": devis, "entreprise": entreprise},
        )

    return weasyprint.HTML(string=html_string, base_url=base_url).write_pdf()


def indexer_devis_valide(devis_id: int, base_url: str = "") -> bool:
    """Indexe le PDF d'un devis validé dans Chroma. Idempotent.

    `RAGService.indexer_devis` purge déjà les anciens vecteurs liés au
    devis avant insertion → on peut rappeler cette fonction sans risque
    de doublons (cas d'une re-validation après modification).

    Renvoie False si le devis n'existe pas, n'est pas validé, ou si
    l'indexation échoue. L'erreur est loguée mais pas propagée — un
    échec d'indexation ne doit pas casser le flux utilisateur (le
    chatbot a `get_details_contenu_devis` en fallback).
    """
    devis = (
        Devis.objects
        .filter(pk=devis_id)
        .select_related("client", "societe", "etude")
        .first()
    )
    if not devis:
        logger.warning("indexer_devis_valide: devis %s introuvable", devis_id)
        return False
    if not devis.valide:
        logger.info("indexer_devis_valide: devis %s non validé, skip", devis_id)
        return False

    try:
        pdf_bytes = _render_devis_pdf_bytes(devis, base_url=base_url)
    except Exception:
        logger.exception("Échec rendu PDF pour indexation devis %s", devis_id)
        return False

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False, prefix=f"devis_{devis.pk}_",
        ) as tmp:
            tmp.write(pdf_bytes)
            tmp_path = tmp.name
        rag = apps.get_app_config("core").rag_service
        return bool(rag.indexer_devis(tmp_path, devis))
    except Exception:
        logger.exception("Échec indexation RAG devis %s", devis_id)
        return False
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                logger.warning("Impossible de supprimer %s", tmp_path)


def purger_index_devis(devis_id: int) -> None:
    """Supprime tous les vecteurs Chroma liés à un devis.

    À appeler lors d'une dévalidation ou d'une suppression de devis,
    pour que le RAG ne renvoie pas de chunks d'un devis qui n'a plus
    cours. Silencieux en cas d'échec (la cohérence du RAG est moins
    critique que celle de la base SQL).
    """
    try:
        rag = apps.get_app_config("core").rag_service
        rag.vector_db.delete(where={"devis_id": devis_id})
        logger.info("Index RAG purgé pour devis %s", devis_id)
    except Exception:
        logger.exception("Échec purge index RAG devis %s", devis_id)


def declencher_indexation_async(devis_id: int, base_url: str = "") -> None:
    """Programme l'indexation après commit de la transaction courante.

    Pourquoi async :
    - Docling met ~30s à analyser un PDF. Bloquer la requête HTTP qui
      valide un devis dégrade l'UX inutilement.
    - L'indexation n'est pas critique : si elle échoue, le devis reste
      validé et `get_details_contenu_devis` continue de répondre.

    Pourquoi `transaction.on_commit` :
    - Sans ça, le thread peut démarrer AVANT que la save() ne soit
      commitée → il lirait l'ancienne valeur de `valide` et skipperait
      l'indexation.

    Pourquoi threading et pas Celery :
    - Le projet n'a pas de broker. Threading + daemon thread est la
      solution la plus légère pour un job rare (1 par validation), non
      critique, et sans besoin de retry orchestré. Si un jour le volume
      justifie Celery, le point de bascule est ici.
    """
    def _run():
        try:
            indexer_devis_valide(devis_id, base_url=base_url)
        except Exception:
            logger.exception("Thread indexation devis %s a planté", devis_id)

    transaction.on_commit(
        lambda: threading.Thread(target=_run, daemon=True).start()
    )
