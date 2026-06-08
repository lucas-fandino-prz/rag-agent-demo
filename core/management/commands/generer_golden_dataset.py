"""
Génère un golden_dataset.jsonl pour l'évaluation RAGAS du RAG.

Les questions factuelles, d'agrégation et de comparaison sont produites
automatiquement à partir des Devis, Factures et Études de coût réels en
base (ground_truth = ORM, source de vérité). Les questions hors_scope /
ambigu restent manuelles et sont ajoutées en fin de fichier.

Usage :
    python manage.py generer_golden_dataset --societe 1
    python manage.py generer_golden_dataset --societe 1 --limit 80 --out chemin.jsonl
    python manage.py generer_golden_dataset --societe 1 --dry-run
"""

import json
import random
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from core.models import Devis, EtudeDeCout, Facture


def _fmt_montant(value) -> str:
    if value is None:
        return "0.00 €"
    return f"{Decimal(value):.2f} €"


def _fmt_qte(value) -> str:
    d = Decimal(value)
    if d == d.to_integral_value():
        return str(int(d))
    return f"{d.normalize():f}"


def _client_label(client) -> str:
    if client is None:
        return "Client inconnu"
    if client.raison_sociale:
        return client.raison_sociale
    full = f"{client.prenom} {client.nom}".strip()
    return full or f"Client #{client.pk}"


def _facture_label(facture) -> str:
    return facture.numero or f"facture brouillon #{facture.pk}"


# --- Lignes "vues par le PDF" ----------------------------------------------
# Pour un devis lié à une EtudeDeCout, le PDF (et donc le RAG indexé) lit
# les lignes via EtudeDeCoutPrestation : PU après marges/coefs, dénomination
# de la Prestation, totaux via get_total_*. Les DevisItem peuvent exister en
# parallèle avec un PU "catalogue" brut, mais ne sont JAMAIS le chiffre du
# PDF — les utiliser ici biaiserait le golden dataset.
# Pour un devis "plat" (sans EDC), on retombe sur DevisItem.

def _devis_totaux(devis):
    """(total_ht, total_tva, total_ttc) cohérents avec le PDF."""
    if devis.etude_id:
        edc = devis.etude
        return edc.get_total_ht(), edc.get_total_tva(), edc.get_total_ttc()
    return devis.total_ht(), devis.total_tva(), devis.total_ttc()


def _devis_lignes(devis):
    """Itère sur les lignes du devis comme le PDF les rend.

    Renvoie une liste de tuples (nom, quantite_decimal, pu_ht, unite) — les
    générateurs n'ont plus à connaître les deux modèles sous-jacents.
    """
    if devis.etude_id:
        out = []
        for ecp in devis.etude.etude_prestations.select_related("prestation").all():
            if not ecp.prestation:
                continue
            out.append((
                ecp.prestation.denomination,
                Decimal(ecp.quantite),
                ecp.get_prestation_ht_unitaire(),
                ecp.prestation.unite or "",
            ))
        return out
    return [
        (
            item.prix.nom,
            Decimal(item.quantite),
            item.prix.prix_unitaire_ht,
            item.prix.unite or "",
        )
        for item in devis.items.all()
    ]


def _devis_nb_lignes(devis):
    if devis.etude_id:
        return devis.etude.etude_prestations.count()
    return devis.items.count()


MANUAL_ENTRIES = [
    {
        "question": "Quelle est la météo prévue demain à Paris ?",
        "ground_truth": "Cette information n'est pas disponible dans les documents indexés.",
        "category": "hors_scope",
        "difficulty": "easy",
    },
    {
        "question": "Quel est le cours de l'action Apple aujourd'hui ?",
        "ground_truth": "Hors scope : les documents indexés ne contiennent pas de données boursières.",
        "category": "hors_scope",
        "difficulty": "easy",
    },
    {
        "question": "Peux-tu me donner la recette d'un gâteau au chocolat ?",
        "ground_truth": "Hors scope : l'assistant ne traite que les données de gestion paysagère.",
        "category": "hors_scope",
        "difficulty": "easy",
    },
    {
        "question": "Combien coûte une haie ?",
        "ground_truth": (
            "Question trop ambiguë : préciser la longueur, le type de haie "
            "et la prestation (taille, plantation, arrachage)."
        ),
        "category": "ambigu",
        "difficulty": "medium",
    },
    {
        "question": "Quel est le montant ?",
        "ground_truth": (
            "Question trop ambiguë : préciser de quel document il s'agit "
            "(devis, facture, étude de coût) et sa référence."
        ),
        "category": "ambigu",
        "difficulty": "medium",
    },
    {
        "question": "Donne-moi la liste de tout.",
        "ground_truth": (
            "Question trop large : préciser le type de document attendu "
            "(devis, factures, études de coût) et le filtre éventuel "
            "(client, période, statut)."
        ),
        "category": "ambigu",
        "difficulty": "easy",
    },
]


class Command(BaseCommand):
    help = (
        "Génère un golden_dataset.jsonl pour l'évaluation RAGAS du RAG devis "
        "à partir des Devis réels d'une société."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--societe",
            type=int,
            required=True,
            help="ID de la société dont on tire les devis (multi-tenant).",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=None,
            help="Nombre maximum de questions auto-générées (hors entrées manuelles).",
        )
        parser.add_argument(
            "--items-par-devis",
            type=int,
            default=2,
            help="Nombre de lignes (PU HT / quantité) sondées par devis. Défaut: 2.",
        )
        parser.add_argument(
            "--items-par-facture",
            type=int,
            default=2,
            help="Nombre de lignes sondées par facture. Défaut: 2.",
        )
        parser.add_argument(
            "--items-par-edc",
            type=int,
            default=2,
            help="Nombre de prestations sondées par étude de coût. Défaut: 2.",
        )
        parser.add_argument(
            "--max-comparaisons",
            type=int,
            default=5,
            help="Nombre maximum de questions de comparaison par type de document.",
        )
        parser.add_argument(
            "--max-agregations",
            type=int,
            default=5,
            help="Nombre maximum de questions d'agrégation par type/critère.",
        )
        parser.add_argument(
            "--seed",
            type=int,
            default=42,
            help="Seed aléatoire pour reproductibilité.",
        )
        parser.add_argument(
            "--out",
            type=Path,
            default=None,
            help="Chemin de sortie (défaut: tests/rag/golden_dataset.jsonl).",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="N'écrit rien, affiche un aperçu sur stdout.",
        )

    def handle(self, *args, **options):
        societe_id = options["societe"]
        limit = options["limit"]
        items_par_devis = options["items_par_devis"]
        items_par_facture = options["items_par_facture"]
        items_par_edc = options["items_par_edc"]
        max_comparaisons = options["max_comparaisons"]
        max_agregations = options["max_agregations"]
        rng = random.Random(options["seed"])

        out_path = options["out"] or Path(settings.BASE_DIR) / "tests" / "rag" / "golden_dataset.jsonl"

        # On ne génère des questions QUE pour les entités effectivement
        # indexées dans le RAG. Cf. `core/services/devis_indexation.py` et
        # `facture_indexation.py` : seuls les devis validés et les factures
        # non-brouillon (avec PDF archivé) sont indexés. Générer des questions
        # sur des brouillons garantit un context_recall=0 → biaise l'eval RAG
        # vers le bas sans rien apprendre sur la qualité du retrieval.
        devis_qs = (
            Devis.objects.filter(societe_id=societe_id, valide=True)
            .select_related("client", "etude")
            .prefetch_related(
                "items__prix",
                # Indispensable pour les devis EDC-linkés : sans ça,
                # _devis_lignes/_devis_totaux émettent N+1 requêtes par devis.
                "etude__etude_prestations__prestation",
                "etude__etude_prestations__prestation__personnels__poste_base",
                "etude__etude_prestations__prestation__materiels__materiel_base",
                "etude__etude_prestations__prestation__fournitures__fourniture_base",
                "etude__etude_prestations__prestation__coefs__coef_base",
                "etude__etude_prestations__prestation__tvas__taxe_base",
                "etude__etude_prestations__taxe",
            )
            .order_by("reference")
        )
        devis_list = list(devis_qs)

        # Pour les factures on exclut les brouillons (pas indexés) ET celles
        # sans PDF archivé sur disque (indexer_facture_emise skip aussi).
        factures_qs = (
            Facture.objects.filter(societe_id=societe_id)
            .exclude(statut="brouillon")
            .exclude(pdf_file="")
            .select_related("client")
            .prefetch_related("lignes", "paiements")
            .order_by("date_emission", "id")
        )
        factures_list = list(factures_qs)

        # Pour les EDC, on garde uniquement celles qui ont au moins un devis
        # validé. Les EDC sans devis validé n'ont aucune empreinte dans Chroma :
        # une question dessus ramène 0 chunk.
        edc_qs = (
            EtudeDeCout.objects.filter(
                societe_id=societe_id,
                is_active=True,
                devis_lies__valide=True,
            )
            .distinct()
            .select_related("client")
            .prefetch_related("etude_prestations__prestation")
            .order_by("date_creation", "id")
        )
        edc_list = list(edc_qs)

        if not devis_list and not factures_list and not edc_list:
            raise CommandError(
                f"Aucun devis, facture ni étude de coût pour la société #{societe_id}."
            )

        self.stdout.write(
            f"📚 {len(devis_list)} devis, {len(factures_list)} factures, "
            f"{len(edc_list)} études de coût pour la société #{societe_id}."
        )

        entries: list[dict] = []
        if devis_list:
            entries.extend(self._gen_devis_factuel(devis_list, items_par_devis, rng, societe_id))
            entries.extend(self._gen_devis_agregation(devis_list, max_agregations, rng, societe_id))
            entries.extend(self._gen_devis_comparaison(devis_list, max_comparaisons, rng, societe_id))
        if factures_list:
            entries.extend(self._gen_facture_factuel(factures_list, items_par_facture, rng, societe_id))
            entries.extend(self._gen_facture_agregation(factures_list, max_agregations, rng, societe_id))
            entries.extend(self._gen_facture_comparaison(factures_list, max_comparaisons, rng, societe_id))
        if edc_list:
            entries.extend(self._gen_edc_factuel(edc_list, items_par_edc, rng, societe_id))
            entries.extend(self._gen_edc_agregation(edc_list, max_agregations, rng, societe_id))
            entries.extend(self._gen_edc_comparaison(edc_list, max_comparaisons, rng, societe_id))

        if limit is not None:
            entries = entries[:limit]

        for entry in MANUAL_ENTRIES:
            entries.append({
                **entry,
                "reference_contexts": [],
                "societe_id": societe_id,
                "devis_id": None,
                "facture_id": None,
                "document_ids": None,
            })

        for idx, entry in enumerate(entries, start=1):
            entry["id"] = f"Q{idx:03d}"
            # Ordre des clés stable pour diffs git lisibles.
            ordered = {
                "id": entry["id"],
                "question": entry["question"],
                "ground_truth": entry["ground_truth"],
                "reference_contexts": entry.get("reference_contexts", []),
                "category": entry["category"],
                "difficulty": entry["difficulty"],
                "societe_id": entry["societe_id"],
                "devis_id": entry.get("devis_id"),
                "facture_id": entry.get("facture_id"),
                "document_ids": entry.get("document_ids"),
            }
            entries[idx - 1] = ordered

        if options["dry_run"]:
            self.stdout.write(self.style.NOTICE(f"\n--- Aperçu ({len(entries)} questions) ---"))
            for e in entries:
                self.stdout.write(json.dumps(e, ensure_ascii=False))
            return

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

        self.stdout.write(self.style.SUCCESS(
            f"✅ {len(entries)} questions écrites dans {out_path}"
        ))

    # --- Générateurs : Devis -------------------------------------------------

    def _gen_devis_factuel(self, devis_list, items_par_devis, rng, societe_id):
        out = []
        for devis in devis_list:
            ref = devis.reference
            client_lbl = _client_label(devis.client)
            total_ht, total_tva, total_ttc = _devis_totaux(devis)

            out.append({
                "question": f"Quel est le total HT du devis {ref} ?",
                "ground_truth": _fmt_montant(total_ht),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "devis_id": devis.pk,
            })
            out.append({
                "question": f"Quel est le total TTC du devis {ref} ?",
                "ground_truth": _fmt_montant(total_ttc),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "devis_id": devis.pk,
            })
            out.append({
                "question": f"Quel est le montant total de TVA du devis {ref} ?",
                "ground_truth": _fmt_montant(total_tva),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "devis_id": devis.pk,
            })
            out.append({
                "question": f"Quel client est associé au devis {ref} ?",
                "ground_truth": client_lbl,
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "devis_id": devis.pk,
            })
            out.append({
                "question": f"Combien de lignes contient le devis {ref} ?",
                "ground_truth": f"{_devis_nb_lignes(devis)} ligne(s).",
                # Comptage = agrégation, pas extraction. Le nombre de lignes
                # n'est jamais imprimé tel quel dans le PDF, le LLM devrait
                # compter dans les chunks — exercice où le RAG est mauvais
                # par construction. À router via SQL côté orchestrateur.
                "category": "agregation",
                "difficulty": "easy",
                "societe_id": societe_id,
                "devis_id": devis.pk,
            })

            lignes = _devis_lignes(devis)
            if not lignes:
                continue
            sample_size = min(items_par_devis, len(lignes))
            for nom, qte, pu_ht, unite in rng.sample(lignes, sample_size):
                unite_lbl = unite or "unité"
                out.append({
                    "question": (
                        f"Quel est le prix unitaire HT de la prestation "
                        f"« {nom} » dans le devis {ref} ?"
                    ),
                    "ground_truth": f"{_fmt_montant(pu_ht)} / {unite_lbl}",
                    "category": "factuel_simple",
                    "difficulty": "easy",
                    "societe_id": societe_id,
                    "devis_id": devis.pk,
                })
                out.append({
                    "question": (
                        f"Quelle est la quantité de « {nom} » "
                        f"dans le devis {ref} ?"
                    ),
                    "ground_truth": f"{_fmt_qte(qte)} {unite_lbl}",
                    "category": "factuel_simple",
                    "difficulty": "easy",
                    "societe_id": societe_id,
                    "devis_id": devis.pk,
                })
        return out

    def _gen_devis_agregation(self, devis_list, max_agregations, rng, societe_id):
        out = []

        # 1) Devis par client
        clients_to_devis = defaultdict(list)
        for d in devis_list:
            if d.client is not None:
                clients_to_devis[d.client.pk].append(d)
        clients_multi = [
            (cid, lst) for cid, lst in clients_to_devis.items() if len(lst) >= 2
        ]
        rng.shuffle(clients_multi)
        for cid, lst in clients_multi[:max_agregations]:
            client_lbl = _client_label(lst[0].client)
            refs = sorted(d.reference for d in lst)
            out.append({
                "question": f"Combien de devis a le client « {client_lbl} » ?",
                "ground_truth": f"{len(lst)} devis : {', '.join(refs)}.",
                "category": "agregation",
                "difficulty": "medium",
                "societe_id": societe_id,
                "devis_id": None,
            })

        # 2) Devis qui contiennent une prestation donnée (par client)
        prix_to_devis_par_client = defaultdict(lambda: defaultdict(set))
        for d in devis_list:
            if d.client is None:
                continue
            for nom, *_ in _devis_lignes(d):
                prix_to_devis_par_client[d.client.pk][nom].add(d.reference)

        candidats = []
        for cid, prix_map in prix_to_devis_par_client.items():
            for nom, refs in prix_map.items():
                if len(refs) >= 2:
                    candidats.append((cid, nom, sorted(refs)))
        rng.shuffle(candidats)
        for cid, nom, refs in candidats[:max_agregations]:
            client_lbl = _client_label(clients_to_devis[cid][0].client)
            out.append({
                "question": (
                    f"Quels devis du client « {client_lbl} » contiennent "
                    f"la prestation « {nom} » ?"
                ),
                "ground_truth": ", ".join(refs) + ".",
                "category": "agregation",
                "difficulty": "medium",
                "societe_id": societe_id,
                "devis_id": None,
            })

        return out

    def _gen_devis_comparaison(self, devis_list, max_comparaisons, rng, societe_id):
        out = []

        # Pour chaque nom de prestation, lister les (devis, PU HT) — PU lu via
        # _devis_lignes pour rester aligné avec ce que rend le PDF.
        prix_index = defaultdict(list)
        for d in devis_list:
            for nom, _qte, pu_ht, *_ in _devis_lignes(d):
                prix_index[nom].append((d, pu_ht))

        candidats = [
            (nom, lst) for nom, lst in prix_index.items() if len({d.pk for d, _ in lst}) >= 2
        ]
        rng.shuffle(candidats)

        for nom, lst in candidats[:max_comparaisons]:
            # On prend deux devis distincts au hasard.
            seen = {}
            for d, pu in lst:
                seen.setdefault(d.pk, (d, pu))
            paire = rng.sample(list(seen.values()), 2)
            (d1, pu1), (d2, pu2) = paire
            if pu1 == pu2:
                verdict = (
                    f"Le PU HT de « {nom} » est identique dans les deux devis : "
                    f"{_fmt_montant(pu1)}."
                )
            else:
                moins_cher = d1 if pu1 < pu2 else d2
                ecart = abs(Decimal(pu1) - Decimal(pu2))
                verdict = (
                    f"{d1.reference} : {_fmt_montant(pu1)} ; "
                    f"{d2.reference} : {_fmt_montant(pu2)}. "
                    f"Moins cher : {moins_cher.reference} (écart {_fmt_montant(ecart)})."
                )
            out.append({
                "question": (
                    f"Compare le prix unitaire HT de « {nom} » entre les devis "
                    f"{d1.reference} et {d2.reference}."
                ),
                "ground_truth": verdict,
                "category": "comparaison",
                "difficulty": "medium",
                "societe_id": societe_id,
                "devis_id": None,
            })
        return out

    # --- Générateurs : Factures ----------------------------------------------

    def _gen_facture_factuel(self, factures_list, items_par_facture, rng, societe_id):
        out = []
        for facture in factures_list:
            label = _facture_label(facture)
            client_lbl = _client_label(facture.client)

            out.append({
                "question": f"Quel est le montant HT de la facture {label} ?",
                "ground_truth": _fmt_montant(facture.montant_ht),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "facture_id": facture.pk,
            })
            out.append({
                "question": f"Quel est le montant TTC de la facture {label} ?",
                "ground_truth": _fmt_montant(facture.montant_ttc),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "facture_id": facture.pk,
            })
            out.append({
                "question": f"Quel est le montant de TVA de la facture {label} ?",
                "ground_truth": _fmt_montant(facture.montant_tva),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "facture_id": facture.pk,
            })
            out.append({
                "question": f"Quel client est facturé sur la facture {label} ?",
                "ground_truth": client_lbl,
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "facture_id": facture.pk,
            })
            out.append({
                "question": f"Quel est le statut de la facture {label} ?",
                "ground_truth": facture.get_statut_display(),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "facture_id": facture.pk,
            })
            out.append({
                "question": f"Quelle est la date d'émission de la facture {label} ?",
                "ground_truth": facture.date_emission.isoformat(),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
                "facture_id": facture.pk,
            })
            if facture.date_echeance:
                out.append({
                    "question": f"Quelle est la date d'échéance de la facture {label} ?",
                    "ground_truth": facture.date_echeance.isoformat(),
                    "category": "factuel_simple",
                    "difficulty": "easy",
                    "societe_id": societe_id,
                    "facture_id": facture.pk,
                })
            # "Reste à payer" est calculé à la volée par get_reste_a_payer()
            # — il n'est imprimé NULLE PART dans le PDF de la facture (le PDF
            # ne montre que le montant TTC). Pas RAG-évaluable : le LLM ne
            # peut pas extraire une valeur absente des chunks. Cette question
            # doit être routée via tools côté orchestrateur (lecture SQL live
            # de la facture + ses paiements). Pas générée ici.

            lignes = list(facture.lignes.all())
            if not lignes:
                continue
            sample_size = min(items_par_facture, len(lignes))
            for ligne in rng.sample(lignes, sample_size):
                out.append({
                    "question": (
                        f"Quel est le prix unitaire HT de la ligne « {ligne.designation} » "
                        f"sur la facture {label} ?"
                    ),
                    "ground_truth": f"{_fmt_montant(ligne.prix_unitaire_ht)} / {ligne.unite}",
                    "category": "factuel_simple",
                    "difficulty": "easy",
                    "societe_id": societe_id,
                    "facture_id": facture.pk,
                })
                out.append({
                    "question": (
                        f"Quelle est la quantité facturée pour « {ligne.designation} » "
                        f"sur la facture {label} ?"
                    ),
                    "ground_truth": f"{_fmt_qte(ligne.quantite)} {ligne.unite}",
                    "category": "factuel_simple",
                    "difficulty": "easy",
                    "societe_id": societe_id,
                    "facture_id": facture.pk,
                })
        return out

    def _gen_facture_agregation(self, factures_list, max_agregations, rng, societe_id):
        out = []

        # 1) Factures par client
        clients_to_factures = defaultdict(list)
        for f in factures_list:
            if f.client is not None:
                clients_to_factures[f.client.pk].append(f)
        clients_multi = [(cid, lst) for cid, lst in clients_to_factures.items() if len(lst) >= 2]
        rng.shuffle(clients_multi)
        for cid, lst in clients_multi[:max_agregations]:
            client_lbl = _client_label(lst[0].client)
            labels = sorted(_facture_label(f) for f in lst)
            out.append({
                "question": f"Combien de factures a-t-on émises pour le client « {client_lbl} » ?",
                "ground_truth": f"{len(lst)} facture(s) : {', '.join(labels)}.",
                "category": "agregation",
                "difficulty": "medium",
                "societe_id": societe_id,
            })

        # 2) Factures par statut
        par_statut = defaultdict(list)
        for f in factures_list:
            par_statut[f.statut].append(f)
        statuts_candidats = [(s, lst) for s, lst in par_statut.items() if lst]
        rng.shuffle(statuts_candidats)
        for statut, lst in statuts_candidats[:max_agregations]:
            statut_lbl = dict(Facture.STATUT_CHOICES).get(statut, statut)
            labels = sorted(_facture_label(f) for f in lst)
            out.append({
                "question": f"Combien de factures ont le statut « {statut_lbl} » ?",
                "ground_truth": f"{len(lst)} facture(s) : {', '.join(labels)}.",
                "category": "agregation",
                "difficulty": "medium",
                "societe_id": societe_id,
            })

        return out

    def _gen_facture_comparaison(self, factures_list, max_comparaisons, rng, societe_id):
        out = []
        if len(factures_list) < 2:
            return out

        # Comparaison de montant TTC entre deux factures du même client (plus pertinent).
        clients_to_factures = defaultdict(list)
        for f in factures_list:
            if f.client is not None and f.numero:
                clients_to_factures[f.client.pk].append(f)
        candidats = [lst for lst in clients_to_factures.values() if len(lst) >= 2]
        rng.shuffle(candidats)

        for lst in candidats[:max_comparaisons]:
            f1, f2 = rng.sample(lst, 2)
            m1, m2 = Decimal(f1.montant_ttc), Decimal(f2.montant_ttc)
            if m1 == m2:
                verdict = (
                    f"Les deux factures ont le même montant TTC : {_fmt_montant(m1)}."
                )
            else:
                plus_grosse = f1 if m1 > m2 else f2
                ecart = abs(m1 - m2)
                verdict = (
                    f"{_facture_label(f1)} : {_fmt_montant(m1)} ; "
                    f"{_facture_label(f2)} : {_fmt_montant(m2)}. "
                    f"Plus élevée : {_facture_label(plus_grosse)} (écart {_fmt_montant(ecart)})."
                )
            out.append({
                "question": (
                    f"Compare le montant TTC des factures {_facture_label(f1)} "
                    f"et {_facture_label(f2)}."
                ),
                "ground_truth": verdict,
                "category": "comparaison",
                "difficulty": "medium",
                "societe_id": societe_id,
            })
        return out

    # --- Générateurs : Études de coût ---------------------------------------

    def _gen_edc_factuel(self, edc_list, items_par_edc, rng, societe_id):
        out = []
        for edc in edc_list:
            denom = edc.denomination
            client_lbl = _client_label(edc.client) if edc.client else (edc.nom_client or "Client inconnu")

            out.append({
                "question": f"Quel est le total HT de l'étude de coût « {denom} » ?",
                "ground_truth": _fmt_montant(edc.get_total_ht()),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
            })
            out.append({
                "question": f"Quel est le total TTC de l'étude de coût « {denom} » ?",
                "ground_truth": _fmt_montant(edc.get_total_ttc()),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
            })
            out.append({
                "question": f"Quel est le total de TVA de l'étude de coût « {denom} » ?",
                "ground_truth": _fmt_montant(edc.get_total_tva()),
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
            })
            out.append({
                "question": f"Quelle est la marge totale de l'étude de coût « {denom} » ?",
                "ground_truth": _fmt_montant(edc.get_total_marge()),
                "category": "factuel_simple",
                "difficulty": "medium",
                "societe_id": societe_id,
            })
            out.append({
                "question": f"Quel client est associé à l'étude de coût « {denom} » ?",
                "ground_truth": client_lbl,
                "category": "factuel_simple",
                "difficulty": "easy",
                "societe_id": societe_id,
            })
            out.append({
                "question": f"Combien de prestations contient l'étude de coût « {denom} » ?",
                "ground_truth": f"{edc.etude_prestations.count()} prestation(s).",
                # Comptage = agrégation (cf. devis "Combien de lignes").
                "category": "agregation",
                "difficulty": "easy",
                "societe_id": societe_id,
            })

            lignes = [ecp for ecp in edc.etude_prestations.all() if ecp.prestation]
            if not lignes:
                continue
            sample_size = min(items_par_edc, len(lignes))
            for ecp in rng.sample(lignes, sample_size):
                presta = ecp.prestation
                out.append({
                    "question": (
                        f"Quelle est la quantité de la prestation « {presta.denomination} » "
                        f"dans l'étude de coût « {denom} » ?"
                    ),
                    "ground_truth": f"{_fmt_qte(ecp.quantite)} {presta.unite or ''}".strip(),
                    "category": "factuel_simple",
                    "difficulty": "easy",
                    "societe_id": societe_id,
                })
        return out

    def _gen_edc_agregation(self, edc_list, max_agregations, rng, societe_id):
        out = []

        # 1) EDC par client (clé = client.pk si dispo, sinon nom_client texte)
        clients_to_edc = defaultdict(list)
        for e in edc_list:
            key = ("client", e.client.pk) if e.client else ("nom", e.nom_client.strip().lower() if e.nom_client else None)
            if key[1] is None:
                continue
            clients_to_edc[key].append(e)
        clients_multi = [(k, lst) for k, lst in clients_to_edc.items() if len(lst) >= 2]
        rng.shuffle(clients_multi)
        for key, lst in clients_multi[:max_agregations]:
            client_lbl = _client_label(lst[0].client) if key[0] == "client" else lst[0].nom_client
            denoms = sorted(e.denomination for e in lst)
            out.append({
                "question": (
                    f"Combien d'études de coût a-t-on créées pour le client "
                    f"« {client_lbl} » ?"
                ),
                "ground_truth": f"{len(lst)} étude(s) : {', '.join(denoms)}.",
                "category": "agregation",
                "difficulty": "medium",
                "societe_id": societe_id,
            })

        # 2) EDC qui contiennent une prestation donnée
        prestation_to_edc = defaultdict(set)
        for e in edc_list:
            for ecp in e.etude_prestations.all():
                if ecp.prestation:
                    prestation_to_edc[ecp.prestation.denomination].add(e.denomination)
        candidats = [(nom, sorted(denoms)) for nom, denoms in prestation_to_edc.items() if len(denoms) >= 2]
        rng.shuffle(candidats)
        for nom, denoms in candidats[:max_agregations]:
            out.append({
                "question": (
                    f"Quelles études de coût contiennent la prestation « {nom} » ?"
                ),
                "ground_truth": ", ".join(denoms) + ".",
                "category": "agregation",
                "difficulty": "medium",
                "societe_id": societe_id,
            })

        return out

    def _gen_edc_comparaison(self, edc_list, max_comparaisons, rng, societe_id):
        out = []
        if len(edc_list) < 2:
            return out

        # Comparaison du total HT entre deux études.
        candidats = list(edc_list)
        rng.shuffle(candidats)
        n = min(max_comparaisons, len(candidats) // 2)
        for i in range(n):
            e1, e2 = candidats[2 * i], candidats[2 * i + 1]
            t1, t2 = Decimal(e1.get_total_ht()), Decimal(e2.get_total_ht())
            if t1 == t2:
                verdict = (
                    f"Les deux études ont le même total HT : {_fmt_montant(t1)}."
                )
            else:
                plus_chere = e1 if t1 > t2 else e2
                ecart = abs(t1 - t2)
                verdict = (
                    f"« {e1.denomination} » : {_fmt_montant(t1)} ; "
                    f"« {e2.denomination} » : {_fmt_montant(t2)}. "
                    f"Plus chère : « {plus_chere.denomination} » (écart {_fmt_montant(ecart)})."
                )
            out.append({
                "question": (
                    f"Compare le total HT des études de coût "
                    f"« {e1.denomination} » et « {e2.denomination} »."
                ),
                "ground_truth": verdict,
                "category": "comparaison",
                "difficulty": "medium",
                "societe_id": societe_id,
            })
        return out
