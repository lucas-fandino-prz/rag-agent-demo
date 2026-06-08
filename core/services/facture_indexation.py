# core/services/facture_indexation.py
# ============================================================
# Indexation RAG des factures ÉMISES (et avoirs).
#
# Différences avec `devis_indexation.py` :
# - L'émission archive le PDF dans `facture.pdf_file` (cf.
#   `facture_emettre`). On lit ce fichier directement plutôt que
#   de re-rendre via WeasyPrint → garantit zéro divergence entre
#   l'index et le PDF que le client a reçu (mention obligatoire
#   pour la conformité Factur-X / facture électronique).
# - Une facture en `brouillon` n'est pas indexée (mutable). Lecture
#   en SQL live via les tools chatbot existants si besoin.
# - Pas de "dévalidation" : une facture émise est figée fiscalement
#   (on émet un avoir pour annuler). Donc pas de purge sur
#   changement de statut, uniquement sur post_delete.
# ============================================================

import logging
import os
import threading

from django.apps import apps
from django.core.files.base import ContentFile
from django.db import transaction

from core.models import Facture

logger = logging.getLogger(__name__)


def _regenerer_pdf_facture(facture: Facture) -> bool:
    """Régénère et archive un PDF pour une facture émise sans PDF disque.

    Utilisé exclusivement par le backfill d'indexation, sur opt-in
    (`--regenerer-pdf`). Cible deux cas :
    - factures créées par `onboarding_demo` en `statut='emise'` direct,
      qui n'ont jamais eu de PDF généré ;
    - factures dont le fichier disque a été perdu (purge media,
      restauration partielle).

    ⚠️ Le PDF régénéré utilise `_generate_facture_pdf_simple` (pas
    Factur-X) et ne prétend PAS correspondre à un exemplaire déjà
    envoyé au client. À n'utiliser que pour alimenter le RAG sur des
    factures démo / non fiscalement engageantes.
    """
    from django.conf import settings
    from django.test import RequestFactory

    from core.views.facture import _generate_facture_pdf_simple

    # `RequestFactory` met `HTTP_HOST=testserver` par défaut, ce qui
    # plante `build_absolute_uri()` si 'testserver' n'est pas dans
    # ALLOWED_HOSTS. On force un host valide piqué dans la conf.
    host = next(
        (h for h in settings.ALLOWED_HOSTS if h and h != "*"),
        "localhost",
    )
    request = RequestFactory().get("/", HTTP_HOST=host)

    try:
        pdf_bytes = _generate_facture_pdf_simple(request, facture)
    except Exception:
        logger.exception(
            "_regenerer_pdf_facture: génération PDF a planté pour facture %s",
            facture.pk,
        )
        return False

    filename = f"facture_{facture.numero or facture.pk}.pdf"
    facture.pdf_file.save(filename, ContentFile(pdf_bytes), save=True)
    logger.info(
        "_regenerer_pdf_facture: PDF régénéré pour facture %s -> %s",
        facture.numero or facture.pk, facture.pdf_file.name,
    )
    return True


def indexer_facture_emise(
    facture_id: int,
    *,
    regenerer_pdf_si_manquant: bool = False,
) -> bool:
    """Indexe le PDF d'une facture émise dans Chroma. Idempotent.

    `RAGService.indexer_facture` purge déjà les anciens vecteurs liés
    à la facture avant insertion → on peut rappeler cette fonction
    sans risque de doublons (cas d'une ré-émission ou d'un backfill).

    Renvoie False si la facture n'existe pas, est en brouillon, ou
    n'a pas de PDF archivé (cas dégradé : émission qui a échoué côté
    PDF). L'erreur est loguée mais pas propagée — un échec
    d'indexation ne doit pas casser le flux utilisateur.

    `regenerer_pdf_si_manquant` (opt-in, off par défaut) régénère un
    PDF approximatif quand `pdf_file` est vide ou quand le fichier
    disque a disparu. Cf. `_regenerer_pdf_facture` pour les caveats.
    """
    facture = (
        Facture.objects
        .filter(pk=facture_id)
        .select_related("client", "societe", "devis", "etude")
        .first()
    )
    if not facture:
        logger.warning("indexer_facture_emise: facture %s introuvable", facture_id)
        return False
    if facture.statut == "brouillon":
        logger.info("indexer_facture_emise: facture %s en brouillon, skip", facture_id)
        return False
    if not facture.pdf_file:
        if not regenerer_pdf_si_manquant:
            logger.warning(
                "indexer_facture_emise: facture %s sans PDF archivé, skip", facture_id,
            )
            return False
        if not _regenerer_pdf_facture(facture):
            return False

    try:
        pdf_path = facture.pdf_file.path
    except (ValueError, NotImplementedError):
        logger.exception(
            "indexer_facture_emise: chemin PDF inaccessible pour facture %s", facture_id,
        )
        return False

    # Le champ peut être renseigné en DB alors que le fichier a été
    # supprimé du disque (purge media, restauration partielle de DB,
    # données de démo). On skip plutôt que de planter Docling.
    if not os.path.exists(pdf_path):
        if not regenerer_pdf_si_manquant:
            logger.warning(
                "indexer_facture_emise: PDF %s introuvable sur disque pour facture %s, skip",
                pdf_path, facture_id,
            )
            return False
        if not _regenerer_pdf_facture(facture):
            return False
        pdf_path = facture.pdf_file.path

    try:
        rag = apps.get_app_config("core").rag_service
        return bool(rag.indexer_facture(pdf_path, facture))
    except Exception:
        logger.exception("Échec indexation RAG facture %s", facture_id)
        return False


def purger_index_facture(facture_id: int) -> None:
    """Supprime tous les vecteurs Chroma liés à une facture.

    À appeler lors d'une suppression de facture (rare en pratique :
    la suppression fiscale est déconseillée — préférer un avoir).
    Silencieux en cas d'échec (la cohérence du RAG est moins
    critique que celle de la base SQL).
    """
    try:
        rag = apps.get_app_config("core").rag_service
        rag.vector_db.delete(where={"facture_id": facture_id})
        logger.info("Index RAG purgé pour facture %s", facture_id)
    except Exception:
        logger.exception("Échec purge index RAG facture %s", facture_id)


def declencher_indexation_async(facture_id: int) -> None:
    """Programme l'indexation après commit de la transaction courante.

    Mêmes raisons qu'avec les devis :
    - Docling met ~30s → ne pas bloquer la requête HTTP d'émission.
    - L'indexation n'est pas critique (le chatbot a un fallback SQL
      live sur les factures en brouillon ; pour les factures émises,
      le pire scénario est l'absence de chunk dans le RAG).
    - `transaction.on_commit` garantit que le thread démarre après
      le save() (il lirait sinon l'ancien statut "brouillon").
    """
    def _run():
        try:
            indexer_facture_emise(facture_id)
        except Exception:
            logger.exception("Thread indexation facture %s a planté", facture_id)

    transaction.on_commit(
        lambda: threading.Thread(target=_run, daemon=True).start()
    )
