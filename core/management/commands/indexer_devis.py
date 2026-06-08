"""
Back-fill des devis VALIDÉS dans l'index RAG.

Sert principalement après un changement de stratégie d'indexation, ou
sur un nouvel environnement, pour rattraper les devis déjà signés. En
fonctionnement normal l'indexation est déclenchée à la validation
(cf. `core.services.devis_indexation.declencher_indexation_async`).

Synchrone : on ré-indexe séquentiellement (Docling ~30s/devis), on ne
veut pas saturer la machine avec des threads pour un job admin ponctuel.
"""

from django.core.management.base import BaseCommand

from core.models import Devis
from core.services.devis_indexation import indexer_devis_valide


class Command(BaseCommand):
    help = (
        "Réindexe les devis VALIDÉS d'une société (ou de toutes) "
        "via le PDF WeasyPrint et le pipeline Docling."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--societe",
            type=int,
            default=None,
            help="ID de la société à réindexer (toutes par défaut).",
        )

    def handle(self, *args, **options):
        # On ne back-fill QUE les devis validés : les brouillons sont
        # exclus du RAG par design (cf. devis_indexation.py).
        qs = Devis.objects.filter(valide=True).select_related(
            "client", "societe", "etude"
        )
        if options["societe"]:
            qs = qs.filter(societe_id=options["societe"])

        total = qs.count()
        if total == 0:
            self.stdout.write(self.style.WARNING("Aucun devis validé à indexer."))
            return

        self.stdout.write(f"Indexation de {total} devis validés...")

        ok, erreurs = 0, 0
        for devis in qs.iterator(chunk_size=20):
            try:
                if indexer_devis_valide(devis.pk):
                    ok += 1
                    self.stdout.write(f"  OK  {devis.reference}")
                else:
                    erreurs += 1
                    self.stderr.write(f"  ERR {devis.reference} (échec silencieux, voir logs)")
            except Exception as e:
                erreurs += 1
                self.stderr.write(f"  ERR {devis.reference} : {e}")

        self.stdout.write(self.style.SUCCESS(
            f"Terminé : {ok} indexés, {erreurs} erreur(s)."
        ))
