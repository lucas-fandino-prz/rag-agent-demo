"""
Back-fill des factures ÉMISES dans l'index RAG.

Sert principalement après un changement de stratégie d'indexation, ou
sur un nouvel environnement, pour rattraper les factures déjà émises.
En fonctionnement normal l'indexation est déclenchée à l'émission
(cf. `core.services.facture_indexation.declencher_indexation_async`).

Synchrone : on ré-indexe séquentiellement (Docling ~30s/facture), on
ne veut pas saturer la machine avec des threads pour un job admin
ponctuel.
"""

from django.core.management.base import BaseCommand

from core.models import Facture
from core.services.facture_indexation import indexer_facture_emise


class Command(BaseCommand):
    help = (
        "Réindexe les factures ÉMISES (et avoirs) d'une société "
        "(ou de toutes) via le PDF archivé et le pipeline Docling."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--societe",
            type=int,
            default=None,
            help="ID de la société à réindexer (toutes par défaut).",
        )
        parser.add_argument(
            "--regenerer-pdf",
            action="store_true",
            help=(
                "Régénère un PDF approximatif (non Factur-X) pour les "
                "factures émises sans PDF archivé ou dont le fichier "
                "disque a disparu, puis indexe. À réserver aux données "
                "démo / dev — ne pas utiliser sur des factures réelles "
                "(le PDF régénéré ne correspond pas à l'exemplaire "
                "envoyé au client)."
            ),
        )

    def handle(self, *args, **options):
        regenerer_pdf = options["regenerer_pdf"]

        # On exclut toujours les brouillons (mutables, pas dans le RAG).
        # Les factures sans PDF archivé sont exclues par défaut (échec
        # d'émission ou seed démo) ; avec --regenerer-pdf on les inclut
        # pour leur fabriquer un PDF d'appoint.
        qs = (
            Facture.objects
            .exclude(statut="brouillon")
            .select_related("client", "societe", "devis", "etude")
        )
        if not regenerer_pdf:
            qs = qs.exclude(pdf_file="")
        if options["societe"]:
            qs = qs.filter(societe_id=options["societe"])

        total = qs.count()
        if total == 0:
            self.stdout.write(self.style.WARNING("Aucune facture émise à indexer."))
            return

        self.stdout.write(f"Indexation de {total} facture(s) émise(s)...")
        if regenerer_pdf:
            self.stdout.write(self.style.WARNING(
                "Mode --regenerer-pdf actif : les factures sans PDF auront "
                "un PDF d'appoint généré (non Factur-X)."
            ))

        ok, erreurs = 0, 0
        for facture in qs.iterator(chunk_size=20):
            label = facture.numero or f"#{facture.pk}"
            try:
                if indexer_facture_emise(
                    facture.pk,
                    regenerer_pdf_si_manquant=regenerer_pdf,
                ):
                    ok += 1
                    self.stdout.write(f"  OK  {label}")
                else:
                    erreurs += 1
                    self.stderr.write(f"  ERR {label} (échec silencieux, voir logs)")
            except Exception as e:
                erreurs += 1
                self.stderr.write(f"  ERR {label} : {e}")

        self.stdout.write(self.style.SUCCESS(
            f"Terminé : {ok} indexées, {erreurs} erreur(s)."
        ))
