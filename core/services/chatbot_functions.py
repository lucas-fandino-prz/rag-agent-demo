# core/services/chatbot.py
# ============================================================
# Fonctions métier pour le chatbot.
#
# PRINCIPE :
# - Chaque fonction reçoit des paramètres simples (str, int)
#   + un objet `societe` (pour le filtre multi-tenant).
# - Chaque fonction retourne une STRING lisible par GPT.
# - On utilise l'ORM Django au lieu du fichier JSON.
#
# Le paramètre `societe` est TOUJOURS passé par la vue,
# jamais par GPT (il ne connaît pas l'ID de la société).
# ============================================================

from datetime import datetime, timedelta
from decimal import Decimal

from django.db.models import Sum, Q, Value
from django.db.models.functions import Concat
from django.utils import timezone

from django.db.models import Avg, Max, Min, Count
from django.contrib.auth import get_user_model
from django.apps import apps   


from core.models import (
    Chantier,
    Client,
    Personnel,
    PersonnelDetails,
    SaisieHeure,
    Devis,
    DevisItem,
    EtudeDeCout,
    EtudeDeCoutPrestation,
    Equipe,
    Note,
    CoutSupplementaire,
    Fourniture,
    FournitureSupplementaire,
    Materiel,
    MaterielSupplementaire,
    MatierePremiere,
    CoefficientDeMarge,
    FraisDeDeplacement,
    Taxe,
    RoleTarif,
    Facture,
    Paiement,
    Prestation,
    PrestationFourniture,
    PrestationMateriel,
    PrestationPersonnel,
    Prix,
    Task,
    AffectationPersonnelPlanning,
    AffectationMaterielPlanning,
    CategorieEtudeCout,
    Unit,
)

User = get_user_model()


# =====================================================================
# HELPERS
# =====================================================================

def _norm(s: str) -> str:
    """Normalise une chaîne : minuscule, sans accents, sans tirets."""
    import unicodedata
    s = s.lower().strip().replace("_", " ").replace("-", " ")
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return s


def _filtrer_par_nom(qs, terme: str, *, exact_field=None, fields=(), full_name_pair=None):
    """
    Variante QuerySet de `_chercher_par_nom`. Renvoie le QS du PREMIER
    niveau de recherche qui matche au moins un objet (4 niveaux comme
    `_chercher_par_nom`), ou un QS vide si rien ne matche.

    Cascader niveau par niveau (au lieu de tout OR-er) évite les faux
    positifs : un terme exact comme "DM-18-0003" ne doit pas remonter
    aussi tous les clients dont le nom contient "DM".
    """
    terme = (terme or "").strip()
    if not terme:
        return qs.none()

    if exact_field:
        match = qs.filter(**{f"{exact_field}__iexact": terme})
        if match.exists():
            return match

    if fields:
        filtre = Q()
        for f in fields:
            filtre |= Q(**{f"{f}__icontains": terme})
        match = qs.filter(filtre)
        if match.exists():
            return match

    if full_name_pair:
        a, b = full_name_pair
        match = qs.annotate(
            _nom_complet=Concat(a, Value(' '), b),
            _nom_complet_inv=Concat(b, Value(' '), a),
        ).filter(
            Q(_nom_complet__icontains=terme)
            | Q(_nom_complet_inv__icontains=terme)
        )
        if match.exists():
            return match

    mots = terme.split()
    if len(mots) > 1 and fields:
        filtre = Q()
        for mot in mots:
            sub = Q()
            for f in fields:
                sub |= Q(**{f"{f}__icontains": mot})
            filtre &= sub
        match = qs.filter(filtre)
        if match.exists():
            return match

    return qs.none()


def _chercher_par_nom(qs, terme: str, *, exact_field=None, fields=(), full_name_pair=None):
    """
    Recherche fuzzy d'un objet dans `qs` en 4 étapes (cf. `_filtrer_par_nom`).
    Retourne le premier match ou None.
    """
    return _filtrer_par_nom(
        qs, terme,
        exact_field=exact_field, fields=fields, full_name_pair=full_name_pair,
    ).first()


# =====================================================================
# CHANTIERS
# =====================================================================

# Mapping entre les noms qu'utilise GPT et les vrais codes dans le modèle
STATUT_MAP = {
    "en_cours": "en_cours",
    "en cours": "en_cours",
    "termine": "cloture",
    "cloture": "cloture",
    "brouillon": "brouillon",
    "nouveau": "brouillon",
    "archive": "archive",
}


def get_chantiers_par_statut(societe, statut: str):
    """
    Récupère les chantiers filtrés par statut.

    Ce que fait cette fonction :
    1. On traduit le statut envoyé par GPT ("termine") vers le vrai code Django ("cloture")
    2. On filtre les chantiers de CETTE société uniquement (multi-tenant)
    3. On retourne la liste des titres
    """
    code = STATUT_MAP.get(_norm(statut), _norm(statut))
    chantiers = Chantier.objects.filter(
        entreprise=societe,   # Filtre multi-tenant OBLIGATOIRE
        status=code,
    ).values_list("titre", flat=True)

    if not chantiers:
        return f"Aucun chantier trouvé avec le statut '{statut}'."
    return f"Chantiers {statut} : " + ", ".join(chantiers)


def get_chantier_details(societe, nom_chantier: str):
    """
    Retourne les infos détaillées d'un chantier.

    On utilise `icontains` pour une recherche partielle insensible à la casse.
    C'est l'équivalent ORM de : "if nom in titre.lower()"
    """
    chantier = Chantier.objects.filter(
        entreprise=societe,
        titre__icontains=nom_chantier,
    ).first()

    if not chantier:
        return "Chantier non trouvé."

    # On construit un dictionnaire lisible pour GPT
    return (
        f"Chantier : {chantier.titre}\n"
        f"- Statut : {chantier.status}\n"
        f"- Client : {chantier.client.nom if chantier.client else 'Non renseigné'}\n"
        f"- Date début : {chantier.date_debut or 'Non renseignée'}\n"
        f"- Date fin : {chantier.date_fin or 'Non renseignée'}\n"
        f"- Adresse : {chantier.adresse or 'Non renseignée'}\n"
        f"- Prix de vente : {chantier.prix_vente or 0}€\n"
        f"- Coût : {chantier.coût or 0}€\n"
        f"- Responsable : {chantier.responsable or 'Non assigné'}\n"
        f"- Description : {chantier.description or 'Aucune'}"
    )


def get_chantiers_par_date(societe, periode: str = "recents"):
    """
    Liste les 3 chantiers les plus récents.

    `order_by('-date_debut')` = tri décroissant par date de début.
    `[:3]` = on prend les 3 premiers (LIMIT 3 en SQL).
    """
    chantiers = Chantier.objects.filter(
        entreprise=societe,
        date_debut__isnull=False,
    ).order_by("-date_debut")[:3]

    if not chantiers:
        return "Aucun chantier avec une date de début renseignée."

    reponse = "Les 3 chantiers les plus récents :\n"
    for c in chantiers:
        reponse += f"- {c.titre} (Début : {c.date_debut.strftime('%d/%m/%Y')})\n"
    return reponse


def get_rentabilite_chantier(societe, nom_chantier: str):
    """
    Calcule la marge d'un chantier = Prix de vente - Coût.

    On utilise Decimal (jamais float !) pour les montants,
    conformément aux conventions du projet.
    """
    chantier = Chantier.objects.filter(
        entreprise=societe,
        titre__icontains=nom_chantier,
    ).first()

    if not chantier:
        return "Chantier introuvable."

    vente = chantier.prix_vente or Decimal("0")
    cout = chantier.coût or Decimal("0")
    marge = vente - cout

    return (
        f"Chantier '{chantier.titre}' : "
        f"Vente {vente}€, Coût {cout}€, Marge : {marge}€."
    )


def get_chantiers_incomplets(societe):
    """Liste les chantiers en brouillon (= à compléter)."""
    brouillons = Chantier.objects.filter(
        entreprise=societe,
        status="brouillon",
    ).values_list("titre", flat=True)

    if not brouillons:
        return "Tous les dossiers de chantiers sont à jour !"
    return "Chantiers à compléter : " + ", ".join(brouillons)


def get_heures_travaillees(societe, user_name: str = None, force_user=None):
    """
    Total des heures saisies par un employé.

    1. On cherche l'utilisateur par son nom (via le modèle User lié à la société)
    2. On agrège ses heures avec `Sum('heures')` (= SELECT SUM(heures) en SQL)

    `force_user` (optionnel) : si fourni, court-circuite la recherche par nom
    et utilise directement ce User. Permet à l'orchestrateur de forcer le
    scope sur l'utilisateur courant (ex: ouvrier qui consulte ses heures).
    """
    if force_user is not None:
        user = force_user
    else:
        user = User.objects.filter(
            entreprise=societe,
            last_name__icontains=user_name,
        ).first()

        if not user:
            user = User.objects.filter(
                entreprise=societe,
                first_name__icontains=user_name,
            ).first()

        if not user:
            return f"Aucun employé trouvé pour '{user_name}'."

    total = SaisieHeure.objects.filter(
        personnel=user,
        chantier__entreprise=societe,
    ).aggregate(total=Sum("heures"))["total"]

    if not total:
        return f"{user.get_full_name()} n'a pas encore saisi d'heures."

    return f"{user.get_full_name()} a travaillé {total} heures au total."


# =====================================================================
# CLIENTS
# =====================================================================

def _chercher_client(societe, terme: str):
    """
    Recherche robuste d'un client par numéro, nom, prénom, raison sociale
    ou combinaison nom+prénom (ex: "Dupré Michel"). Renvoie le premier match.
    """
    return _chercher_par_nom(
        Client.objects.filter(societe=societe),
        terme,
        exact_field="numero_client",
        fields=("nom", "prenom", "raison_sociale"),
        full_name_pair=("nom", "prenom"),
    )


def _filtrer_clients(societe, terme: str):
    """
    Variante QuerySet de `_chercher_client`. Utile quand l'appelant doit
    récupérer TOUS les clients matchant le terme (ex: lister les factures
    de tous les "Martin" d'un coup) plutôt que le premier seulement.
    """
    return _filtrer_par_nom(
        Client.objects.filter(societe=societe),
        terme,
        exact_field="numero_client",
        fields=("nom", "prenom", "raison_sociale"),
        full_name_pair=("nom", "prenom"),
    )


def get_infos_client(societe, nom_client: str):
    """Infos complètes d'un client (identité + coordonnées)."""
    client = _chercher_client(societe, nom_client)

    if not client:
        return "Client introuvable dans la base de données."

    return (
        f"Client {client.prenom} {client.nom} ({client.type_client}) :\n"
        f"- Tél : {client.telephone or 'Non renseigné'}\n"
        f"- Email : {client.email or 'Non renseigné'}\n"
        f"- Adresse : {client.voie or ''}, {client.code_postal or ''} {client.ville or ''}"
    )


def get_clients_par_ville(societe, ville: str):
    """Liste les clients d'une ville."""
    clients = Client.objects.filter(
        societe=societe,
        ville__icontains=ville,
    ).values_list("nom", "prenom")

    if not clients:
        return f"Aucun client enregistré à {ville}."
    noms = [f"{nom} {prenom}" for nom, prenom in clients]
    return f"Clients à {ville} : " + ", ".join(noms)


def get_liste_clients(societe, type_client: str = ""):
    """Liste tous les clients, avec filtre optionnel par type."""
    qs = Client.objects.filter(societe=societe).order_by("nom", "prenom")

    type_aliases = {
        "pro": "professionnel",
        "professionnel": "professionnel",
        "particulier": "particulier",
        "public": "public",
    }

    if type_client:
        resolved = type_aliases.get(type_client.lower().strip(), type_client.lower().strip())
        if resolved in ("professionnel", "particulier", "public"):
            qs = qs.filter(type_client=resolved)

    clients = list(qs.values_list("numero_client", "nom", "prenom", "type_client", "ville")[:50])

    if not clients:
        filtre_txt = f" de type « {type_client} »" if type_client else ""
        return f"Aucun client{filtre_txt} enregistré."

    lignes = []
    for numero, nom, prenom, tc, ville in clients:
        label = f"{prenom} {nom}".strip() if prenom else nom
        lignes.append(f"- {label} (n° {numero}, {tc}, {ville or 'ville N/R'})")

    total = qs.count()
    header = f"{total} client(s) trouvé(s)"
    if type_client:
        header += f" (filtre : {type_client})"
    if total > 50:
        header += f" — affichage des 50 premiers"
    return header + " :\n" + "\n".join(lignes)


def get_statistiques_clients(societe):
    """Répartition particuliers / professionnels / publics."""
    total = Client.objects.filter(societe=societe).count()
    particuliers = Client.objects.filter(societe=societe, type_client="particulier").count()
    pros = Client.objects.filter(societe=societe, type_client="professionnel").count()
    publics = Client.objects.filter(societe=societe, type_client="public").count()

    return (
        f"La base contient {total} clients : "
        f"{particuliers} particulier(s), {pros} professionnel(s) et {publics} public(s)."
    )


def get_contact_complet(societe, nom_ou_prenom: str):
    """Récupère les coordonnées complètes d'un client."""
    client = _chercher_client(societe, nom_ou_prenom)

    if not client:
        return "Aucun contact trouvé pour ce nom."

    return (
        f"Contact pour {client.prenom} {client.nom} :\n"
        f"- Tél : {client.telephone or 'Non renseigné'}\n"
        f"- Email : {client.email or 'Non renseigné'}\n"
        f"- Adresse : {client.voie}, {client.code_postal} {client.ville}"
    )
    
def creer_client(
    societe,
    type_client: str,
    nom: str,
    email: str = None,
    site_web: str = None,
    telephone: str = None,
    adresse: str = None,
    siret: str = None,
):
    """Crée un nouveau client pour la société."""
    import re
    from django.utils import timezone

    # --- Validation type_client ---
    types_valides = {"professionnel", "particulier", "public"}
    # Accepter les raccourcis courants
    alias = {"pro": "professionnel", "parti": "particulier", "part": "particulier"}
    type_client = alias.get(type_client.lower().strip(), type_client.lower().strip())

    if type_client not in types_valides:
        return f"Type de client invalide : '{type_client}'. Valeurs acceptées : professionnel, particulier, public."

    if not nom or not nom.strip():
        return "Le nom / raison sociale est obligatoire."

    nom = nom.strip()

    # --- Validation SIRET (14 chiffres) ---
    if siret:
        siret = siret.replace(" ", "")
        if not re.fullmatch(r"\d{14}", siret):
            return "Le SIRET doit contenir exactement 14 chiffres."

    # --- Génération numéro client unique ---
    base = re.sub(r"[^A-Z0-9]", "", nom[:4].upper()) or "CLI"
    timestamp = timezone.now().strftime("%y%m%d%H%M%S")
    numero = f"{base}{timestamp}"
    counter = 1
    original_numero = numero
    while Client.objects.filter(numero_client=numero).exists():
        numero = f"{original_numero}{counter}"
        counter += 1
    numero = numero[:20]

    # --- Création ---
    is_pro = type_client in ("professionnel", "public")
    client = Client.objects.create(
        societe=societe,
        numero_client=numero,
        type_client=type_client,
        nom=nom if not is_pro else "",
        raison_sociale=nom if is_pro else None,
        email=email,
        site_web=site_web,
        telephone=telephone or "",
        adresse=adresse or "",
        siret=siret,
    )

    return (
        f"Client créé avec succès :\n"
        f"- N° client : {client.numero_client}\n"
        f"- {'Raison sociale' if is_pro else 'Nom'} : {nom}\n"
        f"- Type : {client.get_type_client_display()}"
    )


def modifier_client(
    societe,
    nom_ou_numero: str,
    nouveau_nom: str = None,
    email: str = None,
    telephone: str = None,
    adresse: str = None,
    siret: str = None,
    site_web: str = None,
):
    """Modifie un client existant. Seuls les champs fournis sont mis à jour."""
    import re

    client = _chercher_client(societe, nom_ou_numero)

    if not client:
        return f"Aucun client trouvé pour '{nom_ou_numero}'."

    # Validation SIRET
    if siret:
        siret = siret.replace(" ", "")
        if not re.fullmatch(r"\d{14}", siret):
            return "Le SIRET doit contenir exactement 14 chiffres."

    modifications = []

    if nouveau_nom is not None:
        if client.type_client in ("professionnel", "public"):
            client.raison_sociale = nouveau_nom
        else:
            client.nom = nouveau_nom
        modifications.append(f"Nom/Raison sociale → {nouveau_nom}")

    if email is not None:
        client.email = email
        modifications.append(f"Email → {email}")

    if telephone is not None:
        client.telephone = telephone
        modifications.append(f"Téléphone → {telephone}")

    if adresse is not None:
        client.adresse = adresse
        modifications.append(f"Adresse → {adresse}")

    if siret is not None:
        client.siret = siret
        modifications.append(f"SIRET → {siret}")

    if site_web is not None:
        client.site_web = site_web
        modifications.append(f"Site web → {site_web}")

    if not modifications:
        return "Aucune modification demandée."

    client.save()
    return (
        f"Client '{client}' (n° {client.numero_client}) modifié :\n"
        + "\n".join(f"- {m}" for m in modifications)
    )


def supprimer_client(societe, nom_ou_numero: str):
    """Recherche un client et retourne ses infos pour confirmation (ne supprime PAS)."""
    client = _chercher_client(societe, nom_ou_numero)

    if not client:
        return f"Aucun client trouvé pour '{nom_ou_numero}'."

    return (
        f"CONFIRMATION_REQUISE|{client.pk}|"
        f"Client trouvé : {client.prenom} {client.nom} (n° {client.numero_client}). "
        f"Demande confirmation à l'utilisateur avant de supprimer."
    )


def executer_suppression_client(societe, client_id: int):
    """Supprime définitivement un client après confirmation."""
    try:
        client = Client.objects.get(pk=client_id, societe=societe)
    except Client.DoesNotExist:
        return "Client introuvable. La suppression a été annulée."

    label = str(client)
    numero = client.numero_client
    client.delete()

    return f"Client '{label}' (n° {numero}) supprimé définitivement."


# =====================================================================
# DEVIS
# =====================================================================

def get_liste_devis(societe, statut: str = "tous"):
    """Liste tous les devis de la société, avec filtre optionnel sur le statut."""
    qs = Devis.objects.filter(societe=societe).select_related("client").order_by("-date_creation")

    if statut == "valide":
        qs = qs.filter(valide=True)
    elif statut == "en_attente":
        qs = qs.filter(valide=False)

    if not qs.exists():
        return f"Aucun devis trouvé (filtre : {statut})."

    lignes = []
    for d in qs[:50]:
        client_nom = d.client.nom if d.client else "Sans client"
        st = "Validé" if d.valide else "En attente"
        montant = f"{d.total_ht():.2f}€ HT" if d.items.exists() else "—"
        lignes.append(f"- {d.reference} | {client_nom} | {d.date_creation.strftime('%d/%m/%Y')} | {st} | {montant}")

    total = qs.count()
    entete = f"{total} devis trouvé(s)"
    if statut != "tous":
        entete += f" (filtre : {statut})"
    entete += " :\n"
    return entete + "\n".join(lignes)


def get_statut_devis(societe, reference_ou_id: str):
    """Vérifie si un devis est validé (recherche par référence, ID ou nom de client)."""
    clients_qs = _filtrer_clients(societe, reference_ou_id)
    devis = Devis.objects.filter(
        societe=societe,
    ).filter(
        Q(reference__icontains=reference_ou_id)
        | Q(pk__icontains=reference_ou_id)
        | Q(client__in=clients_qs)
    ).select_related("client").first()

    if not devis:
        return f"Aucun devis trouvé pour '{reference_ou_id}'."

    statut = "Validé" if devis.valide else "En attente"
    client_nom = devis.client.nom if devis.client else "Sans client"
    return f"Le devis {client_nom} — {devis.reference} du {devis.date_creation.strftime('%d/%m/%Y')} est : {statut}."


def get_statistiques_devis(societe):
    """Taux de conversion des devis."""
    total = Devis.objects.filter(societe=societe).count()
    valides = Devis.objects.filter(societe=societe, valide=True).count()

    if total == 0:
        return "Aucun devis dans la base."

    taux = (valides / total) * 100
    return (
        f"Sur {total} devis, {valides} sont validés, "
        f"soit un taux de transformation de {taux:.1f}%."
    )


def get_devis_a_relancer(societe):
    """Liste les devis non validés."""
    en_attente = Devis.objects.filter(
        societe=societe,
        valide=False,
    ).select_related("client")

    if not en_attente:
        return "Tous les devis envoyés ont été validés !"
    lignes = []
    for d in en_attente:
        client_nom = d.client.nom if d.client else "Sans client"
        lignes.append(f"- {client_nom} — {d.reference}")
    return "Devis à relancer :\n" + "\n".join(lignes)


def telecharger_devis(societe, reference_ou_id: str):
    """
    Recherche un devis et prépare son téléchargement.
    La recherche porte sur la référence, l'ID ou le nom du client, sans
    filtre de statut (validés et en attente sont pris en compte).

    - Si un seul devis correspond : retourne 'TROUVE|<pk>|<texte>' pour
      que la vue stocke l'id en session et demande confirmation.
    - Si plusieurs devis correspondent : retourne une liste numérotée
      (tous statuts confondus) pour que l'utilisateur précise lequel.
    - Sinon : message d'erreur.
    """
    terme = (reference_ou_id or "").strip()
    if not terme:
        return "Précisez une référence de devis ou un nom de client."

    clients_qs = _filtrer_clients(societe, terme)
    devis_qs = (
        Devis.objects.filter(societe=societe)
        .filter(
            Q(reference__icontains=terme)
            | Q(pk__icontains=terme)
            | Q(client__in=clients_qs)
        )
        .select_related("client")
        .order_by("-date_creation")
    )

    total = devis_qs.count()
    if total == 0:
        return f"Aucun devis trouvé pour '{terme}'."

    if total == 1:
        devis = devis_qs.first()
        client_nom = devis.client.nom if devis.client else "Sans client"
        date_str = devis.date_creation.strftime("%d/%m/%Y")
        statut = "validé" if devis.valide else "en attente"
        texte = (
            f"Devis [{devis.reference}] trouvé ({client_nom}, du {date_str}, {statut}). "
            f"Souhaitez-vous télécharger le fichier ?"
        )
        return f"TROUVE|{devis.pk}|{texte}"

    lignes = [f"{total} devis trouvés pour '{terme}' (tous statuts) :"]
    for d in devis_qs[:10]:
        client_nom = d.client.nom if d.client else "Sans client"
        date_str = d.date_creation.strftime("%d/%m/%Y")
        statut = "validé" if d.valide else "en attente"
        lignes.append(f"- {d.reference} — {client_nom} — {date_str} ({statut})")
    lignes.append(
        "Indiquez la référence exacte du devis à télécharger."
    )
    return "\n".join(lignes)


def confirmer_telechargement(societe, confirmation: str):
    """
    Fonction marqueur — la logique réelle (lecture session + injection de
    l'URL de téléchargement dans la réponse JSON) est gérée dans la vue
    chatbot_api. Ne jamais appeler directement.
    """
    return "confirmer_telechargement doit être traitée dans la vue."




# =====================================================================
# ETUDES DE COUT
# =====================================================================

def get_etudes_actives(societe):
    """Liste les études de coût actives.

    Le résumé devis lié (via `_resume_devis_lies`) est ajouté pour que le LLM
    distingue immédiatement une EDC brouillon (« aucun devis généré ») d'une
    EDC avec devis généré — critique quand un même client a les deux cas
    (ex. un client donné avec une EDC brouillon + une EDC avec devis validé).
    """
    etudes = EtudeDeCout.objects.filter(
        societe=societe,
        is_active=True,
    ).select_related("client").prefetch_related("devis_lies")

    if not etudes:
        return "Aucune étude de coût active."

    lignes = []
    for e in etudes:
        client_nom = e.client.nom if e.client else e.nom_client or "N/A"
        lignes.append(
            f"- {e.denomination} (client : {client_nom}, {_resume_devis_lies(e)})"
        )
    return "Études de coût actives :\n" + "\n".join(lignes)


# =====================================================================
# EQUIPES
# =====================================================================

def get_composition_equipe(societe, nom_equipe: str):
    """Récupère le chef et les membres d'une équipe."""
    equipe = Equipe.objects.filter(
        entreprise=societe,
        nom__icontains=nom_equipe,
    ).prefetch_related("membres").select_related("chef").first()

    if not equipe:
        return f"Équipe '{nom_equipe}' introuvable."

    chef = equipe.chef.get_full_name() if equipe.chef else "Aucun chef"
    membres = [m.get_full_name() for m in equipe.membres.all()]
    membres_str = ", ".join(membres) if membres else "Aucun membre"

    return f"L'équipe '{equipe.nom}' est dirigée par {chef}. Membres : {membres_str}."


# =====================================================================
# FACTURES
# =====================================================================

def _montants_facture(facture):
    """Renvoie (numero_label, montant_ht, montant_tva, montant_ttc) pour une facture.

    Pour un brouillon, `numero` est None et les montants en BDD valent 0.00
    (figés uniquement à l'émission via `Facture.calculer_montants`). On les
    recalcule ici depuis les lignes pour qu'ils soient exposables au chatbot.
    """
    if facture.statut == "brouillon":
        ht = Decimal("0.00")
        tva = Decimal("0.00")
        for ligne in facture.lignes.all():
            ht += ligne.montant_ht()
            tva += ligne.montant_tva()
        ttc = ht + tva
        numero = facture.numero or f"BROUILLON #{facture.pk}"
    else:
        ht = facture.montant_ht or Decimal("0.00")
        tva = facture.montant_tva or Decimal("0.00")
        ttc = facture.montant_ttc or Decimal("0.00")
        numero = facture.numero or f"#{facture.pk}"
    return numero, ht, tva, ttc


def get_factures_en_retard(societe):
    """Liste les factures impayées dont l'échéance est dépassée."""
    maintenant = timezone.now().date()
    retards = Facture.objects.filter(
        societe=societe,
        date_echeance__lt=maintenant,
    ).exclude(
        statut__in=["payee", "brouillon", "annulee"],
    ).select_related("client")

    if not retards:
        return "Aucune facture en retard de paiement !"

    lignes = []
    for f in retards:
        jours = (maintenant - f.date_echeance).days
        numero, ht, _tva, ttc = _montants_facture(f)
        lignes.append(
            f"- {numero} ({f.client.nom}) : {ht:.2f}€ HT / {ttc:.2f}€ TTC "
            f"(Retard : {jours} jours)"
        )
    return "Factures à relancer :\n" + "\n".join(lignes)


def get_bilan_financier(societe):
    """Total HT par statut de facture."""
    factures = Facture.objects.filter(societe=societe)

    bilan = {}
    for f in factures:
        bilan.setdefault(f.statut, Decimal("0"))
        bilan[f.statut] += f.montant_ht or Decimal("0")

    if not bilan:
        return "Aucune facture enregistrée."

    reponse = "Bilan financier (HT) :\n"
    for statut, total in bilan.items():
        reponse += f"- {statut.capitalize()} : {total:.2f}€\n"
    return reponse


# =====================================================================
# NOTES
# =====================================================================

def get_notes_chantier(societe, nom_chantier: str):
    """Récupère les notes liées à un chantier."""
    notes = Note.objects.filter(
        chantier__entreprise=societe,
        chantier__titre__icontains=nom_chantier,
        is_secret=False,
    ).select_related("auteur").order_by("-date_creation")[:10]

    if not notes:
        return f"Aucune note pour le chantier '{nom_chantier}'."

    lignes = []
    for n in notes:
        auteur = n.auteur.get_full_name() if n.auteur else "Anonyme"
        date = n.date_creation.strftime("%d/%m/%Y")
        lignes.append(f"- (ID {n.pk}) [{date}] {auteur} : {n.message[:100]}")
    return f"Notes pour '{nom_chantier}' :\n" + "\n".join(lignes)


    


# =====================================================================
# COEFFICIENTS DE MARGE
# =====================================================================

def get_coefficient_marge(societe, nom_marge: str = "Marge de base"):
    """Récupère le pourcentage d'une marge."""
    marge = CoefficientDeMarge.objects.filter(
        societe=societe,
        nom_de_la_marge__icontains=nom_marge,
    ).first()

    if not marge:
        return f"Marge '{nom_marge}' non trouvée."
    return f"Le taux pour '{marge.nom_de_la_marge}' est de {marge.pourcentage}%."


# =====================================================================
# ÉCRITURE — CHANTIERS
# =====================================================================

def creer_chantier(societe, titre: str, client: str, description: str = "", prix: str = "0.00", adresse: str = ""):
    """
    Crée un nouveau chantier en base de données.

    1. On cherche le client par son nom (car GPT envoie un nom, pas un ID)
    2. On crée le chantier avec les infos fournies
    3. Le chantier est lié à la société de l'utilisateur (multi-tenant)

    Note : prix arrive en string depuis GPT, on le convertit en Decimal.
    """
    try:
        # Chercher le client par nom
        client_obj = Client.objects.filter(
            societe=societe,
            nom__icontains=client,
        ).first()

        chantier = Chantier.objects.create(
            entreprise=societe,
            titre=titre,
            description=description or "",
            adresse=adresse or "",
            prix_vente=Decimal(str(prix)) if prix else Decimal("0"),
            client=client_obj,  # None si le client n'est pas trouvé
            status="brouillon",
        )

        client_info = f" pour le client {client_obj.nom}" if client_obj else f" (client '{client}' non trouvé en base, à associer manuellement)"
        return f"Chantier '{titre}' créé (ID: {chantier.pk}){client_info}."

    except Exception as e:
        return f"Erreur lors de la création : {str(e)}"


def modifier_statut_chantier(societe, nom_ou_id: str, nouveau_statut: str):
    """
    Modifie le statut d'un chantier.

    1. On cherche le chantier par titre, ID ou nom du client
    2. On traduit le statut GPT vers le code Django (ex: "termine" → "cloture")
    3. On sauvegarde
    """
    try:
        # Recherche par ID ou par titre ou par nom du client
        clients_qs = _filtrer_clients(societe, nom_ou_id)
        chantier = Chantier.objects.filter(
            entreprise=societe,
        ).filter(
            Q(pk__icontains=nom_ou_id) |
            Q(titre__icontains=nom_ou_id) |
            Q(client__in=clients_qs)
        ).first()

        if not chantier:
            return f"Aucun chantier trouvé pour '{nom_ou_id}'."

        ancien_statut = chantier.get_status_display()

        # Traduire le statut envoyé par GPT
        code = STATUT_MAP.get(_norm(nouveau_statut), _norm(nouveau_statut))
        chantier.status = code
        chantier.save(update_fields=["status"])

        return (
            f"Statut mis à jour pour '{chantier.titre}' : "
            f"{ancien_statut} → {chantier.get_status_display()}."
        )

    except Exception as e:
        return f"Erreur : {str(e)}"


def assigner_responsable_chantier(societe, nom_ou_id: str, nouveau_responsable: str):
    """
    Assigne un responsable (conducteur de chantier) à un chantier.

    1. On cherche le chantier par titre ou ID
    2. On cherche l'utilisateur par nom/prénom
    3. On met à jour le champ `responsable` du chantier

    Le champ `responsable` est limité aux utilisateurs avec le rôle 'conducteur'
    (limit_choices_to dans le modèle), mais on cherche quand même
    dans tous les utilisateurs de la société pour être souple.
    """
    try:
        # 1. Trouver le chantier
        clients_qs = _filtrer_clients(societe, nom_ou_id)
        chantier = Chantier.objects.filter(
            entreprise=societe,
        ).filter(
            Q(pk__icontains=nom_ou_id) |
            Q(titre__icontains=nom_ou_id) |
            Q(client__in=clients_qs)
        ).first()

        if not chantier:
            return f"Aucun chantier trouvé pour '{nom_ou_id}'."

        # 2. Trouver l'utilisateur
        user = User.objects.filter(
            entreprise=societe,
        ).filter(
            Q(last_name__icontains=nouveau_responsable) |
            Q(first_name__icontains=nouveau_responsable)
        ).first()

        if not user:
            return f"Aucun employé trouvé pour '{nouveau_responsable}'."

        # 3. Mettre à jour
        ancien = chantier.responsable.get_full_name() if chantier.responsable else "Aucun"
        chantier.responsable = user
        chantier.save(update_fields=["responsable"])

        return (
            f"Responsable de '{chantier.titre}' mis à jour : "
            f"{ancien} → {user.get_full_name()}."
        )

    except Exception as e:
        return f"Erreur : {str(e)}"


# =====================================================================
# COUTS SUPPLEMENTAIRES
# =====================================================================

def ajouter_depense_chantier(societe, nom_ou_id: str, montant: str, description: str):
    """
    Ajoute une dépense (coût supplémentaire) à un chantier.

    1. On cherche le chantier par titre, ID ou nom du client
    2. On crée un CoutSupplementaire avec le montant HT et la description
    """
    try:
        clients_qs = _filtrer_clients(societe, nom_ou_id)
        chantier = Chantier.objects.filter(
            entreprise=societe,
        ).filter(
            Q(pk__icontains=nom_ou_id) |
            Q(titre__icontains=nom_ou_id) |
            Q(client__in=clients_qs)
        ).first()

        if not chantier:
            return f"Aucun chantier trouvé pour '{nom_ou_id}'."

        cout = CoutSupplementaire.objects.create(
            chantier=chantier,
            denomination=description,
            prix_ht=Decimal(str(montant)),
        )

        return (
            f"Dépense ajoutée au chantier '{chantier.titre}' : "
            f"{description} — {cout.prix_ht}€ HT."
        )

    except Exception as e:
        return f"Erreur : {str(e)}"


def get_couts_supplementaires(societe, nom_chantier: str):
    """Liste les frais supplémentaires d'un chantier."""
    couts = CoutSupplementaire.objects.filter(
        chantier__entreprise=societe,
        chantier__titre__icontains=nom_chantier,
    )
    if not couts:
        return f"Aucun coût supplémentaire pour le chantier '{nom_chantier}'."

    lignes = []
    total = Decimal("0")
    for c in couts:
        lignes.append(f"- {c.denomination} : {c.prix_ht}€ HT")
        total += c.prix_ht or Decimal("0")
    return f"Frais supplémentaires pour '{nom_chantier}' :\n" + "\n".join(lignes) + f"\nTotal : {total}€ HT."


# =====================================================================
# DEVIS (compléments)
# =====================================================================

def get_devis_par_mois(societe, mois: str, annee: str = "2026"):
    """Trouve les devis créés lors d'un mois précis."""
    try:
        devis = Devis.objects.filter(
            societe=societe,
            date_creation__month=int(mois),
            date_creation__year=int(annee),
        ).select_related("client")
    except (ValueError, TypeError):
        return "Format de mois ou année invalide."

    if not devis:
        return f"Aucun devis trouvé pour {mois}/{annee}."
    lignes = []
    for d in devis:
        client_nom = d.client.nom if d.client else "Sans client"
        lignes.append(f"{client_nom} — {d.reference}")
    return f"Devis créés en {mois}/{annee} : " + ", ".join(lignes)


def get_details_contenu_devis(societe, reference_devis: str):
    """Détail complet d'un devis (recherche par référence ou nom de client).

    Les devis existent sous deux formes :
    - Devis lié à une EtudeDeCout : les vraies lignes vivent sur
      EtudeDeCoutPrestation et embarquent override de prix, marges,
      ramener_à_unité, TVA par ligne et catégorie. C'est ce que rend le
      PDF WeasyPrint, donc c'est la source de vérité.
    - Devis "plat" sans étude : DevisItem direct, prix catalogue × quantité.

    Les chiffres ici DOIVENT correspondre exactement au PDF du devis,
    sinon le LLM va halluciner sur l'écart. On utilise donc les méthodes
    `get_prestation_*` du modèle EtudeDeCoutPrestation (mêmes que la vue
    `generate_devis_etude`).
    """
    # Résolution du / des Devis ciblé(s) : référence d'abord, puis client.
    devis_qs = (
        Devis.objects
        .filter(societe=societe, reference__icontains=reference_devis)
        .select_related("client", "etude")
    )
    if not devis_qs.exists():
        clients_qs = _filtrer_clients(societe, reference_devis)
        devis_qs = (
            Devis.objects
            .filter(societe=societe, client__in=clients_qs)
            .select_related("client", "etude")
        )

    if not devis_qs.exists():
        return f"Aucun devis trouvé pour '{reference_devis}'."

    blocs = []
    for devis in devis_qs:
        client_nom = devis.client.nom if devis.client else "Sans client"
        statut = "validé" if devis.valide else "brouillon"
        date_val = (
            f" (validé le {devis.date_validation:%d/%m/%Y})"
            if devis.valide and devis.date_validation else ""
        )

        entete = (
            f"Devis {devis.reference} — {client_nom} — statut : {statut}{date_val}"
        )
        lignes = [entete]

        if devis.etude_id:
            # Source de vérité = EtudeDeCoutPrestation (override + marge + TVA + cat)
            categorie_courante = object()  # sentinelle distincte de None
            total_ht = Decimal("0.00")
            total_tva = Decimal("0.00")
            total_ttc = Decimal("0.00")
            ecps = (
                devis.etude.etude_prestations
                .select_related("prestation", "categorie", "taxe")
                .all()
            )
            if not ecps:
                lignes.append("(Aucune prestation dans l'étude liée.)")
            for ecp in ecps:
                if not ecp.prestation:
                    continue
                cat = ecp.categorie.nom if ecp.categorie else "Sans catégorie"
                if cat != categorie_courante:
                    lignes.append(f"\n[{cat}]")
                    categorie_courante = cat

                pu_ht = ecp.get_prestation_ht_unitaire()
                line_ht = ecp.get_prestation_ht_total()
                tva_pct = ecp.get_prestation_tva_percent()
                line_tva = ecp.get_prestation_tva_amount()
                line_ttc = ecp.get_prestation_ttc_total()
                override_flag = (
                    " [prix override]"
                    if ecp.prix_unitaire_ht_override is not None else ""
                )
                lignes.append(
                    f"- {ecp.prestation.denomination} : {ecp.quantite} × "
                    f"{pu_ht:.2f}€ HT = {line_ht:.2f}€ HT "
                    f"(TVA {tva_pct:.1f}% → {line_ttc:.2f}€ TTC){override_flag}"
                )
                total_ht += line_ht
                total_tva += line_tva
                total_ttc += line_ttc

            lignes.append(
                f"\nTotaux : {total_ht:.2f}€ HT + {total_tva:.2f}€ TVA = "
                f"{total_ttc:.2f}€ TTC"
            )
        else:
            # Devis plat — pas d'override, calcul direct via DevisItem
            items = (
                devis.items.select_related("prix").all()
            )
            if not items:
                lignes.append("(Aucune ligne dans ce devis.)")
            total_ht = Decimal("0.00")
            total_tva = Decimal("0.00")
            for item in items:
                nom = item.prix.nom if item.prix else "Article inconnu"
                st_ht = item.sous_total_ht()
                st_tva = item.sous_total_tva()
                tva_pct = (item.prix.tva * 100) if item.prix else Decimal("0")
                lignes.append(
                    f"- {nom} : {item.quantite} × "
                    f"{(item.prix.prix_unitaire_ht if item.prix else 0):.2f}€ HT "
                    f"= {st_ht:.2f}€ HT (TVA {tva_pct:.1f}%)"
                )
                total_ht += st_ht
                total_tva += st_tva
            lignes.append(
                f"\nTotaux : {total_ht:.2f}€ HT + {total_tva:.2f}€ TVA = "
                f"{(total_ht + total_tva):.2f}€ TTC"
            )

        blocs.append("\n".join(lignes))

    return "\n\n---\n\n".join(blocs)


def get_besoin_materiau(societe, nom_materiau: str):
    """Quantité totale d'un matériau sur l'ensemble des devis."""
    items = DevisItem.objects.filter(
        devis__societe=societe,
        prix__nom__icontains=nom_materiau,
    )
    total_qte = items.aggregate(total=Sum("quantite"))["total"]
    count = items.count()

    if count == 0:
        return f"Le matériau '{nom_materiau}' n'est prévu dans aucun devis."
    return f"Besoin total pour '{nom_materiau}' : {total_qte} unités ({count} ligne(s))."


def verifier_prix_unitaire(societe, nom_article: str):
    """Prix unitaire moyen d'un article dans les devis."""
    items = DevisItem.objects.filter(
        devis__societe=societe,
        prix__nom__icontains=nom_article,
    ).select_related("prix")

    if not items:
        return "Article non trouvé."

    prix_trouves = []
    for item in items:
        if item.quantite and item.prix:
            prix_trouves.append(item.prix.prix_unitaire_ht)

    if not prix_trouves:
        return "Pas de données de prix exploitables."

    moyenne = sum(prix_trouves) / len(prix_trouves)
    return f"Le prix unitaire moyen pour '{nom_article}' est de {moyenne:.2f}€ HT."


# =====================================================================
# EQUIPES (compléments)
# =====================================================================

def get_equipe_par_chef(societe, nom_chef: str):
    """Trouve les équipes dirigées par une personne."""
    equipes = Equipe.objects.filter(
        entreprise=societe,
    ).filter(
        Q(chef__last_name__icontains=nom_chef) | Q(chef__first_name__icontains=nom_chef)
    ).values_list("nom", flat=True)

    if not equipes:
        return f"Aucune équipe n'est dirigée par {nom_chef}."
    return f"{nom_chef} dirige : " + ", ".join(equipes)


def trouver_equipe_de_membre(societe, nom_membre: str):
    """Cherche dans quelle équipe se trouve un membre."""
    equipes = Equipe.objects.filter(
        entreprise=societe,
    ).filter(
        Q(membres__last_name__icontains=nom_membre) |
        Q(membres__first_name__icontains=nom_membre)
    ).select_related("chef").distinct()

    if not equipes:
        return f"'{nom_membre}' n'a été trouvé dans aucune équipe."

    lignes = []
    for e in equipes:
        chef = e.chef.get_full_name() if e.chef else "Aucun chef"
        lignes.append(f"- {e.nom} (Chef : {chef})")
    return f"{nom_membre} fait partie de :\n" + "\n".join(lignes)


def creer_equipe(societe, nom_equipe: str, nom_chef: str = None, noms_membres: str = None, couleur: str = None):
    """
    Crée une nouvelle équipe.

    1. On vérifie qu'une équipe avec ce nom n'existe pas déjà
    2. On cherche le chef par nom/prénom/username (optionnel)
    3. On cherche les membres par noms séparés par des virgules (optionnel)
    4. On crée l'équipe avec une couleur (optionnelle, défaut #4CAF50)
    """
    try:
        if Equipe.objects.filter(entreprise=societe, nom__iexact=nom_equipe).exists():
            return f"Une équipe '{nom_equipe}' existe déjà."

        # Chercher le chef
        chef = None
        if nom_chef:
            chef = _chercher_personnel(societe, nom_chef)

        equipe = Equipe.objects.create(
            entreprise=societe,
            nom=nom_equipe,
            chef=chef,
            code_couleur=couleur or "#4CAF50",
        )

        # Ajouter les membres
        membres_ajoutes = []
        non_trouves = []
        if noms_membres:
            for nom in noms_membres.split(","):
                nom = nom.strip()
                if not nom:
                    continue
                membre = _chercher_personnel(societe, nom)
                if membre:
                    equipe.membres.add(membre)
                    membres_ajoutes.append(membre.get_full_name())
                else:
                    non_trouves.append(nom)

        chef_info = f", chef : {chef.get_full_name()}" if chef else ""
        membres_info = f", membres : {', '.join(membres_ajoutes)}" if membres_ajoutes else ""
        couleur_info = f", couleur : {equipe.code_couleur}"
        avertissement = ""
        if non_trouves:
            avertissement = (
                f"\nAttention : {', '.join(non_trouves)} non trouvé(s) dans le personnel. "
                f"Pour les ajouter, rendez-vous dans la section Personnel de l'application avant de les affecter à une équipe."
            )
        if nom_chef and not chef:
            avertissement += (
                f"\nLe chef '{nom_chef}' n'a pas été trouvé dans le personnel."
            )

        return f"Équipe '{equipe.nom}' créée{chef_info}{membres_info}{couleur_info}.{avertissement}"

    except Exception as e:
        return f"Erreur : {str(e)}"


def modifier_equipe(societe, nom_equipe: str, nouveau_nom: str = None, nom_chef: str = None,
                    ajouter_membres: str = None, retirer_membres: str = None, couleur: str = None):
    """
    Modifie une équipe existante.
    On peut changer le nom, le chef, la couleur, ajouter ou retirer des membres.
    """
    try:
        equipe = Equipe.objects.filter(
            entreprise=societe,
            nom__icontains=nom_equipe,
        ).prefetch_related("membres").select_related("chef").first()

        if not equipe:
            return f"Équipe '{nom_equipe}' introuvable."

        modifications = []

        if nouveau_nom:
            equipe.nom = nouveau_nom
            modifications.append(f"nom → {nouveau_nom}")

        if nom_chef:
            chef = _chercher_personnel(societe, nom_chef)
            if chef:
                equipe.chef = chef
                modifications.append(f"chef → {chef.get_full_name()}")
            else:
                modifications.append(f"chef '{nom_chef}' non trouvé dans le personnel")

        if couleur:
            equipe.code_couleur = couleur
            modifications.append(f"couleur → {couleur}")

        equipe.save()

        if ajouter_membres:
            for nom in ajouter_membres.split(","):
                nom = nom.strip()
                if not nom:
                    continue
                membre = _chercher_personnel(societe, nom)
                if membre:
                    equipe.membres.add(membre)
                    modifications.append(f"+ {membre.get_full_name()}")
                else:
                    modifications.append(f"'{nom}' non trouvé")

        if retirer_membres:
            for nom in retirer_membres.split(","):
                nom = nom.strip()
                if not nom:
                    continue
                membre = _chercher_personnel(societe, nom)
                if membre:
                    equipe.membres.remove(membre)
                    modifications.append(f"- {membre.get_full_name()}")
                else:
                    modifications.append(f"'{nom}' non trouvé")

        if not modifications:
            return f"Aucune modification demandée pour l'équipe '{equipe.nom}'."

        return f"Équipe '{equipe.nom}' modifiée :\n" + "\n".join(f"- {m}" for m in modifications)

    except Exception as e:
        return f"Erreur : {str(e)}"


def supprimer_equipe(societe, nom_equipe: str):
    """Supprime une équipe par son nom."""
    try:
        equipe = Equipe.objects.filter(
            entreprise=societe,
            nom__icontains=nom_equipe,
        ).first()

        if not equipe:
            return f"Équipe '{nom_equipe}' introuvable."

        nom = equipe.nom
        nb_membres = equipe.membres.count()
        equipe.delete()

        return f"Équipe '{nom}' supprimée ({nb_membres} membre(s) libéré(s))."

    except Exception as e:
        return f"Erreur : {str(e)}"


# =====================================================================
# PRESTATIONS ETUDES DE COUT
# =====================================================================

def get_prestations_etude(societe, nom_etude: str):
    """Liste les prestations d'une étude de coût."""
    lignes_edc = EtudeDeCoutPrestation.objects.filter(
        etude__societe=societe,
        etude__denomination__icontains=nom_etude,
    ).select_related("prestation")

    if not lignes_edc:
        return f"Aucune prestation pour l'étude '{nom_etude}'."

    lignes = []
    for lp in lignes_edc:
        nom = lp.prestation.denomination if lp.prestation else "?"
        prix_spe = f" (Prix forcé : {lp.prix_unitaire_ht_override}€)" if lp.prix_unitaire_ht_override else ""
        lignes.append(f"- {nom} : {lp.quantite} unité(s){prix_spe}")
    return f"Prestations pour '{nom_etude}' :\n" + "\n".join(lignes)


def get_prestations_avec_prix_specifique(societe):
    """Liste les prestations avec un prix override."""
    modifies = EtudeDeCoutPrestation.objects.filter(
        etude__societe=societe,
        prix_unitaire_ht_override__isnull=False,
    ).select_related("prestation", "etude")

    if not modifies:
        return "Toutes les prestations utilisent les tarifs standards."

    lignes = []
    for m in modifies:
        lignes.append(
            f"- {m.prestation.denomination} (Étude: {m.etude.denomination}) → {m.prix_unitaire_ht_override}€"
        )
    return "Prestations avec prix modifiés :\n" + "\n".join(lignes)


def get_volume_prestation_totale(societe, nom_presta: str):
    """Quantité totale d'une prestation à travers toutes les études."""
    result = EtudeDeCoutPrestation.objects.filter(
        etude__societe=societe,
        prestation__denomination__icontains=nom_presta,
    ).aggregate(total=Sum("quantite"), nb=Count("id"))

    if not result["nb"]:
        return f"La prestation '{nom_presta}' n'apparaît dans aucune étude."
    return f"'{nom_presta}' : volume total de {result['total']} sur {result['nb']} étude(s)."


# =====================================================================
# ETUDES DE COUT (compléments)
# =====================================================================

def get_etude_par_client(societe, nom_client: str):
    """Études liées à un client.

    Affiche pour chaque étude le résumé de son / ses devis lié(s) — un client
    peut très bien avoir plusieurs EDC dont certaines avec devis généré et
    d'autres encore en brouillon (sans devis). Sans cette info dans le
    listing, le LLM les confond et propose une mauvaise action sur la
    mauvaise EDC.
    """
    clients_qs = _filtrer_clients(societe, nom_client)
    etudes = EtudeDeCout.objects.filter(
        societe=societe,
    ).filter(
        # `client` = FK vers Client (cas standard) ; `nom_client` = champ
        # texte libre sur EtudeDeCout (étude créée sans rattachement client).
        Q(client__in=clients_qs) | Q(nom_client__icontains=nom_client)
    ).prefetch_related("devis_lies")

    if not etudes:
        return f"Aucune étude trouvée pour le client '{nom_client}'."

    lignes = []
    for e in etudes:
        statut = "Active" if e.is_active else "Archivée"
        lignes.append(
            f"- {e.denomination} (Créée le {e.date_creation.strftime('%d/%m/%Y')}) "
            f"[{statut}, {_resume_devis_lies(e)}]"
        )
    return f"Études pour {nom_client} :\n" + "\n".join(lignes)


def get_etudes_obsoletes(societe, jours_max: int = 90):
    """Études actives de plus de X jours."""
    seuil = timezone.now() - timedelta(days=jours_max)
    obsoletes = EtudeDeCout.objects.filter(
        societe=societe,
        is_active=True,
        date_creation__lt=seuil,
    )

    if not obsoletes:
        return "Toutes les études actives sont récentes."

    lignes = []
    for e in obsoletes:
        age = (timezone.now() - e.date_creation).days
        lignes.append(f"- {e.denomination} ({age} jours)")
    return f"Études à recalculer (+ de {jours_max} jours) :\n" + "\n".join(lignes)


# =====================================================================
# FACTURES (compléments)
# =====================================================================

def get_factures_client(societe, nom_client: str, statut: str = None):
    """Toutes les factures d'un client (brouillons inclus). `statut` optionnel
    pour filtrer (brouillon, emise, payee, annulee, tous)."""
    clients_qs = _filtrer_clients(societe, nom_client)
    qs = Facture.objects.filter(
        societe=societe,
        client__in=clients_qs,
    ).select_related("client").prefetch_related("lignes").order_by("-date_emission")

    statut_norm = (statut or "").strip().lower()
    if statut_norm and statut_norm != "tous":
        qs = qs.filter(statut=statut_norm)

    factures = list(qs)
    if not factures:
        suffixe = f" en statut '{statut_norm}'" if statut_norm and statut_norm != "tous" else ""
        return f"Aucune facture pour le client '{nom_client}'{suffixe}."

    lignes = []
    for f in factures:
        type_doc = "Avoir" if f.is_avoir else "Facture"
        numero, ht, _tva, ttc = _montants_facture(f)
        lignes.append(
            f"- {numero} ({f.date_emission.strftime('%d/%m/%Y')}) : "
            f"{ht:.2f}€ HT / {ttc:.2f}€ TTC [{f.statut.upper()}] {type_doc}"
        )
    return f"Historique pour {nom_client} :\n" + "\n".join(lignes)


def get_factures_par_statut(societe, statut: str):
    """Liste les factures filtrées par statut (brouillon, emise, payee, annulee).

    Utilisé notamment pour exposer les BROUILLONS, qui n'ont pas de numéro
    séquentiel ni de montants figés en BDD : on les recalcule à la volée
    depuis les lignes pour les afficher proprement.
    """
    statut_norm = (statut or "").strip().lower()
    statuts_valides = {"brouillon", "emise", "payee", "annulee"}
    if statut_norm not in statuts_valides:
        return (
            f"Statut '{statut}' invalide. "
            f"Valeurs acceptées : {', '.join(sorted(statuts_valides))}."
        )

    factures = (
        Facture.objects.filter(societe=societe, statut=statut_norm)
        .select_related("client")
        .prefetch_related("lignes")
        .order_by("-date_emission", "-id")
    )

    if not factures:
        return f"Aucune facture en statut '{statut_norm}'."

    lignes = []
    for f in factures:
        type_doc = "Avoir" if f.is_avoir else "Facture"
        numero, ht, _tva, ttc = _montants_facture(f)
        lignes.append(
            f"- {numero} ({f.client.nom}, {f.date_emission.strftime('%d/%m/%Y')}) : "
            f"{ht:.2f}€ HT / {ttc:.2f}€ TTC {type_doc}"
        )
    return f"Factures en statut '{statut_norm}' ({len(lignes)}) :\n" + "\n".join(lignes)


def get_tva_a_prevoir(societe):
    """TVA collectée sur les factures émises ou payées."""
    result = Facture.objects.filter(
        societe=societe,
        statut__in=["emise", "payee"],
    ).aggregate(total_tva=Sum("montant_tva"), nb=Count("id"))

    if not result["nb"]:
        return "Aucune TVA collectée."
    return f"TVA à prévoir : {result['total_tva']:.2f}€ sur {result['nb']} facture(s)."


def get_liste_avoirs(societe):
    """Liste tous les avoirs émis."""
    avoirs = Facture.objects.filter(
        societe=societe,
        is_avoir=True,
    ).select_related("client")

    if not avoirs:
        return "Aucun avoir émis."

    lignes = []
    for a in avoirs:
        lignes.append(f"- {a.client.nom} (ID: {a.pk}) : {a.montant_ttc}€ [{a.objet}]")
    return "Avoirs enregistrés :\n" + "\n".join(lignes)


def verifier_facturation_etude(societe, nom_etude: str):
    """Vérifie si une étude a généré une facture."""
    facture = Facture.objects.filter(
        societe=societe,
    ).filter(
        Q(objet__icontains=nom_etude) | Q(etude__denomination__icontains=nom_etude)
    ).prefetch_related("lignes").first()

    if not facture:
        return f"Aucune facture pour l'étude '{nom_etude}'."

    numero, ht, _tva, ttc = _montants_facture(facture)
    return (
        f"L'étude '{nom_etude}' est liée à la facture {numero} "
        f"en statut '{facture.statut}' pour {ht:.2f}€ HT / {ttc:.2f}€ TTC."
    )


# =====================================================================
# FOURNITURES
# =====================================================================

def get_prix_fourniture(societe, nom_article: str):
    """Prix HT et unité d'une fourniture."""
    f = Fourniture.objects.filter(societe=societe, nom__icontains=nom_article).first()
    if not f:
        return f"L'article '{nom_article}' n'est pas dans le catalogue."
    return f"'{f.nom}' : {f.prix_ht}€ HT / {f.unite or 'unité'}."


def calculer_cout_fournitures(societe, nom_article: str, quantite: float):
    """Coût total pour une quantité donnée."""
    f = Fourniture.objects.filter(societe=societe, nom__icontains=nom_article).first()
    if not f:
        return f"Article '{nom_article}' introuvable."
    total = f.prix_ht * Decimal(str(quantite))
    return f"Pour {quantite} {f.unite or 'unité'}(s) de {f.nom} : {total:.2f}€ HT."


def chercher_fourniture_par_usage(societe, mot_cle: str):
    """Cherche une fourniture par nom."""
    resultats = Fourniture.objects.filter(societe=societe, nom__icontains=mot_cle)
    if not resultats:
        return f"Aucune fourniture pour '{mot_cle}'."
    lignes = [f"- {f.nom} ({f.prix_ht}€/{f.unite or 'unité'})" for f in resultats]
    return f"Articles pour '{mot_cle}' :\n" + "\n".join(lignes)


def get_depenses_fournitures_chantier(societe, nom_chantier: str):
    """Total des fournitures achetées pour un chantier."""
    fournitures = FournitureSupplementaire.objects.filter(
        chantier__entreprise=societe, chantier__titre__icontains=nom_chantier,
    )
    if not fournitures:
        return f"Aucune fourniture supplémentaire pour '{nom_chantier}'."

    details = []
    total = Decimal("0")
    for fs in fournitures:
        st = (fs.quantite or Decimal("0")) * (fs.prix_unitaire_ht or Decimal("0"))
        total += st
        details.append(f"- {fs.nom} ({fs.quantite} {fs.unite or 'u'}) : {st:.2f}€ HT")
    return "\n".join(details) + f"\n\nTotal fournitures : {total:.2f}€ HT."


def get_achats_par_fournisseur(societe, nom_fournisseur: str):
    """Achats chez un fournisseur."""
    achats = FournitureSupplementaire.objects.filter(
        chantier__entreprise=societe, fournisseur__icontains=nom_fournisseur,
    )
    if not achats:
        return f"Aucun achat chez '{nom_fournisseur}'."

    lignes = []
    total = Decimal("0")
    for a in achats:
        montant = (a.quantite or Decimal("0")) * (a.prix_unitaire_ht or Decimal("0"))
        total += montant
        lignes.append(f"- {a.nom} ({a.date_saisie}) : {montant:.2f}€ HT")
    return f"Historique chez {nom_fournisseur} (Total: {total:.2f}€) :\n" + "\n".join(lignes)


def get_achats_recents(societe, nb_jours: int = 7):
    """Fournitures saisies récemment."""
    from datetime import date as date_cls
    seuil = date_cls.today() - timedelta(days=nb_jours)
    achats = FournitureSupplementaire.objects.filter(
        chantier__entreprise=societe, date_saisie__gte=seuil,
    ).select_related("chantier").order_by("-date_saisie")[:10]

    if not achats:
        return f"Aucun achat dans les {nb_jours} derniers jours."
    lignes = [f"- {a.date_saisie} : {a.nom} pour {a.chantier.titre}" for a in achats]
    return "Derniers achats :\n" + "\n".join(lignes)


# =====================================================================
# FRAIS DE DEPLACEMENT
# =====================================================================

def calculer_forfait_deplacement(societe, nom_zone: str, nb_jours: int, nb_personnes: int = 1):
    """Coût total (coefficient + paniers) pour une zone."""
    fd = FraisDeDeplacement.objects.filter(societe=societe, nom__icontains=nom_zone).first()
    if not fd:
        return f"Zone '{nom_zone}' non trouvée."

    total_paniers = fd.panier_repas * nb_jours * nb_personnes
    total_depl = fd.coefficient * nb_jours
    total = total_paniers + total_depl
    return (
        f"Zone '{fd.nom}' sur {nb_jours} jours ({nb_personnes} pers.) :\n"
        f"- Frais de route : {total_depl:.2f}€\n"
        f"- Paniers repas : {total_paniers:.2f}€\n"
        f"Total : {total:.2f}€"
    )


def get_info_panier_repas(societe, nom_zone: str):
    """Montant du panier repas pour une zone."""
    fd = FraisDeDeplacement.objects.filter(societe=societe, nom__icontains=nom_zone).first()
    if not fd:
        return "Zone inconnue."
    return f"Le panier repas pour '{fd.nom}' est de {fd.panier_repas}€."


def get_zones_deplacement_triees(societe):
    """Toutes les zones triées par coefficient."""
    zones = FraisDeDeplacement.objects.filter(societe=societe).order_by("coefficient")
    if not zones:
        return "Aucune zone de déplacement configurée."
    lignes = [f"- {z.nom} : {z.coefficient}€ (Panier : {z.panier_repas}€)" for z in zones]
    return "Frais de déplacement :\n" + "\n".join(lignes)


# =====================================================================
# MATERIEL
# =====================================================================

def calculer_cout_materiel(societe, nom_machine: str, nb_heures: float):
    """Coût d'utilisation d'une machine."""
    m = Materiel.objects.filter(societe=societe, nom__icontains=nom_machine).first()
    if not m:
        return f"Machine '{nom_machine}' non trouvée."
    total = m.taux_horaire * Decimal(str(nb_heures))
    return f"{m.nom} : {m.taux_horaire}€/h x {nb_heures}h = {total:.2f}€ HT."


def get_catalogue_materiel(societe):
    """Liste complète du matériel."""
    materiels = Materiel.objects.filter(societe=societe)
    if not materiels:
        return "Aucun matériel enregistré."
    lignes = [f"- {m.nom} : {m.taux_horaire}€/h" for m in materiels]
    return "Parc matériel :\n" + "\n".join(lignes)


def comparer_prix_materiel(societe, nom_machine: str, prix_externe: float):
    """Compare taux interne vs location externe."""
    m = Materiel.objects.filter(societe=societe, nom__icontains=nom_machine).first()
    if not m:
        return "Machine non trouvée."
    interne = float(m.taux_horaire)
    if interne < prix_externe:
        return f"Tarif interne ({interne}€) < externe ({prix_externe}€). Utilisez votre machine."
    return f"Location externe ({prix_externe}€) plus rentable que le taux interne ({interne}€)."


def get_utilisation_materiel_chantier(societe, nom_chantier: str):
    """Coût matériel sur un chantier."""
    mats = MaterielSupplementaire.objects.filter(
        chantier__entreprise=societe, chantier__titre__icontains=nom_chantier,
    )
    if not mats:
        return f"Aucun matériel supplémentaire pour '{nom_chantier}'."

    details = []
    total = Decimal("0")
    for ms in mats:
        st = (ms.quantite or Decimal("0")) * (ms.prix_unitaire_ht or Decimal("0"))
        total += st
        details.append(f"- {ms.nom} : {ms.quantite} ({ms.origine}) → {st:.2f}€ HT")
    return "\n".join(details) + f"\n\nCoût total matériel : {total:.2f}€ HT."


def get_materiel_par_date(societe, date_recherche: str):
    """Matériel utilisé à une date précise (DD/MM/YYYY)."""
    try:
        dt = datetime.strptime(date_recherche, "%d/%m/%Y").date()
    except ValueError:
        return "Format de date invalide (DD/MM/YYYY)."

    mats = MaterielSupplementaire.objects.filter(
        chantier__entreprise=societe, date_saisie=dt,
    ).select_related("chantier")
    if not mats:
        return f"Aucune activité matérielle le {date_recherche}."
    lignes = [f"- {ms.nom} sur {ms.chantier.titre} ({ms.quantite} {ms.origine})" for ms in mats]
    return f"Activité matériel du {date_recherche} :\n" + "\n".join(lignes)


def get_frequence_utilisation(societe, nom_machine: str):
    """Fréquence d'utilisation d'une machine."""
    mats = MaterielSupplementaire.objects.filter(
        chantier__entreprise=societe,
    ).filter(Q(materiel__nom__icontains=nom_machine) | Q(nom_libre__icontains=nom_machine))
    result = mats.aggregate(total=Sum("quantite"), nb=Count("id"))
    if not result["nb"]:
        return f"'{nom_machine}' n'a pas été enregistrée sur le terrain."
    return f"'{nom_machine}' : {result['nb']} sortie(s), volume total de {result['total']}."


# =====================================================================
# MATIERES PREMIERES
# =====================================================================

def get_alerte_stock_matieres(societe, seuil_alerte: float = 50.0):
    """Matières premières en stock faible."""
    alertes = MatierePremiere.objects.filter(quantite_disponible__lte=Decimal(str(seuil_alerte)))
    if not alertes:
        return "Tous les stocks sont au-dessus du seuil."
    lignes = [f"- {m.nom} : {m.quantite_disponible} {m.unite} (Seuil: {seuil_alerte})" for m in alertes]
    return "Stocks à surveiller :\n" + "\n".join(lignes)


def get_valeur_stock_total(societe):
    """Valeur totale du stock."""
    matieres = MatierePremiere.objects.all()
    if not matieres:
        return "Aucune matière première enregistrée."

    total_achat = Decimal("0")
    total_revente = Decimal("0")
    for m in matieres:
        if m.cout_unitaire_achat and m.quantite_disponible:
            total_achat += m.quantite_disponible * m.cout_unitaire_achat
        if m.cout_unitaire_revente and m.quantite_disponible:
            total_revente += m.quantite_disponible * m.cout_unitaire_revente

    marge = total_revente - total_achat
    return (
        f"Bilan matières premières :\n"
        f"- Valeur d'achat : {total_achat:.2f}€\n"
        f"- Valeur de revente : {total_revente:.2f}€\n"
        f"- Marge brute : {marge:.2f}€"
    )


def get_consommation_matiere(societe, nom_matiere: str):
    """Quantité consommée d'une matière première."""
    m = MatierePremiere.objects.filter(nom__icontains=nom_matiere).first()
    if not m:
        return f"Matière '{nom_matiere}' non trouvée."

    initiale = m.quantite_initiale or Decimal("0")
    dispo = m.quantite_disponible or Decimal("0")
    conso = initiale - dispo
    pourcentage = (conso / initiale * 100) if initiale else 0
    return (
        f"Suivi de {m.nom} :\n"
        f"- Consommé : {conso:.2f} {m.unite}\n"
        f"- En stock : {dispo:.2f} {m.unite}\n"
        f"- Utilisation : {pourcentage:.1f}%"
    )


# =====================================================================
# NOTES (compléments)
# =====================================================================

def get_notes_confidentielles(societe):
    """Notes secrètes (gestionnaires uniquement)."""
    secrets = Note.objects.filter(
        chantier__entreprise=societe, is_secret=True,
    ).select_related("chantier", "auteur").order_by("-date_creation")[:20]

    if not secrets:
        return "Aucune note confidentielle."
    lignes = [f"- {n.chantier.titre} ({n.date_creation.strftime('%d/%m/%Y')}) : {n.message[:100]}" for n in secrets]
    return "Notes confidentielles :\n" + "\n".join(lignes)


def chercher_dans_notes(societe, mot_cle: str):
    """Cherche un mot dans les notes publiques."""
    notes = Note.objects.filter(
        chantier__entreprise=societe, is_secret=False, message__icontains=mot_cle,
    ).select_related("chantier", "auteur")[:20]

    if not notes:
        return f"Aucun résultat pour '{mot_cle}'."
    lignes = []
    for n in notes:
        auteur = n.auteur.get_full_name() if n.auteur else "Anonyme"
        lignes.append(f"[{n.chantier.titre}] {auteur}: {n.message[:100]}")
    return f"Résultats pour '{mot_cle}' :\n" + "\n".join(lignes)


def _attacher_photos_a_note(note, pending_photos):
    """Crée un NoteMedia pour chaque photo en attente et nettoie le fichier tmp.

    `pending_photos` est une liste de dicts `{photo_id, file_path, nom}` posée
    en session par la vue `chatbot_upload_photo`. Les chemins sont relatifs à
    `MEDIA_ROOT`. Renvoie le nombre de photos effectivement attachées.
    """
    if not pending_photos:
        return 0

    from pathlib import Path
    from django.conf import settings
    from django.core.files import File
    from core.models import NoteMedia

    media_root = Path(settings.MEDIA_ROOT).resolve()
    nb = 0
    for entry in pending_photos:
        if not isinstance(entry, dict):
            continue
        rel = entry.get("file_path")
        nom = entry.get("nom") or "photo.jpg"
        if not rel:
            continue
        try:
            abs_path = (media_root / rel).resolve()
        except (OSError, ValueError):
            continue
        # Garde-fou path traversal : refuse tout chemin hors de MEDIA_ROOT.
        if not str(abs_path).startswith(str(media_root)) or not abs_path.exists():
            continue
        try:
            with open(abs_path, "rb") as fh:
                media = NoteMedia(note=note, media_type="image")
                media.file.save(nom, File(fh), save=True)
            try:
                abs_path.unlink()
            except OSError:
                pass
            nb += 1
        except OSError:
            continue
    return nb


def ajouter_note_technique(
    societe,
    nom_chantier: str,
    message: str,
    secret: bool = False,
    *,
    auteur=None,
    pending_photos=None,
):
    """
    Ajoute une note technique à un chantier.

    1. On cherche le chantier par son nom
    2. On crée une Note liée à ce chantier
    3. Si des photos sont en attente (uploadées via le bouton + du chatbot),
       elles sont attachées à la note comme NoteMedia.
    """
    try:
        chantier = Chantier.objects.filter(
            entreprise=societe,
            titre__icontains=nom_chantier,
        ).first()

        if not chantier:
            return f"Aucun chantier trouvé pour '{nom_chantier}'."

        note = Note.objects.create(
            chantier=chantier,
            auteur=auteur,
            message=message,
            is_secret=secret,
        )

        nb_photos = _attacher_photos_a_note(note, pending_photos)

        type_note = "confidentielle" if secret else "publique"
        suffix_photos = (
            f" avec {nb_photos} photo{'s' if nb_photos > 1 else ''}"
            if nb_photos else ""
        )
        return (
            f"Note {type_note}{suffix_photos} ajoutée au chantier '{chantier.titre}' : "
            f"{message[:80]}{'...' if len(message) > 80 else ''}"
        )

    except Exception as e:
        return f"Erreur : {str(e)}"


def attacher_photos_a_note_existante(societe, id_note: int, *, pending_photos=None):
    """
    Attache les photos en attente (uploadées via le bouton + du chatbot) à
    une note existante identifiée par son ID. Utilisé quand l'utilisateur
    veut compléter une note déjà créée plutôt que d'en créer une nouvelle.
    """
    if not pending_photos:
        return (
            "Aucune photo en attente. Demandez à l'utilisateur d'en uploader "
            "via le bouton + de la zone de saisie."
        )
    try:
        note = Note.objects.filter(
            chantier__entreprise=societe,
            pk=id_note,
        ).first()

        if not note:
            return f"Aucune note trouvée avec l'id {id_note} dans cette société."

        nb = _attacher_photos_a_note(note, pending_photos)
        if not nb:
            return "Aucune photo n'a pu être attachée (fichiers introuvables ou expirés)."
        return (
            f"{nb} photo{'s' if nb > 1 else ''} attachée"
            f"{'s' if nb > 1 else ''} à la note du chantier '{note.chantier.titre}'."
        )

    except Exception as e:
        return f"Erreur : {str(e)}"


def modifier_note(societe, id_note: int, nouveau_message: str):
    """
    Modifie le contenu d'une note existante.

    1. On cherche la note par ID en vérifiant qu'elle appartient à la société
    2. On met à jour le message
    """
    try:
        note = Note.objects.filter(
            chantier__entreprise=societe,
            pk=id_note,
        ).first()

        if not note:
            return f"Note ID {id_note} introuvable."

        if note.is_secret:
            return f"La note ID {id_note} est confidentielle et ne peut pas être modifiée via le chatbot."

        ancien = note.message[:50]
        note.message = nouveau_message
        note.save(update_fields=["message"])

        return (
            f"Note ID {id_note} modifiée sur '{note.chantier.titre}' : "
            f"'{ancien}...' → '{nouveau_message[:80]}'"
        )

    except Exception as e:
        return f"Erreur : {str(e)}"


def supprimer_note(societe, id_note: int):
    """
    Supprime une note par son ID.

    1. On vérifie que la note appartient à la société (multi-tenant)
    2. On la supprime
    """
    try:
        note = Note.objects.filter(
            chantier__entreprise=societe,
            pk=id_note,
        ).first()

        if not note:
            return f"Note ID {id_note} introuvable."

        if note.is_secret:
            return f"La note ID {id_note} est confidentielle et ne peut pas être supprimée via le chatbot."

        chantier_titre = note.chantier.titre
        contenu = note.message[:50] if note.message else "vide"
        note.delete()

        return f"Note ID {id_note} supprimée du chantier '{chantier_titre}' (contenu : '{contenu}...')."

    except Exception as e:
        return f"Erreur : {str(e)}"


# =====================================================================
# PERSONNEL
# =====================================================================


def calculer_cout_salarial(societe, nom_employe: str, nb_heures: float):
    """Coût d'un employé selon son taux horaire."""
    user = _chercher_personnel(societe, nom_employe)
    if not user:
        return f"Employé '{nom_employe}' non trouvé."

    taux = user.taux_horaire_ht or Decimal("0")
    total = taux * Decimal(str(nb_heures))
    return f"Coût pour {user.get_full_name()} ({user.role}) : {nb_heures}h x {taux}€ = {total:.2f}€ HT."


def get_liste_personnel(societe):
    """Liste complète du personnel de la société."""
    users = User.objects.filter(entreprise=societe).order_by("role", "last_name", "first_name")
    if not users:
        return "Aucun personnel enregistré."
    lignes = []
    for u in users:
        taux = u.get_taux_effectif() if hasattr(u, 'get_taux_effectif') else u.taux_horaire_ht
        taux_str = f"{taux:.2f}€/h" if taux else "non défini"
        statut = "actif" if u.actif else "inactif"
        tel = f" | Tél: {u.phone_number}" if u.phone_number else ""
        lignes.append(f"- {u.get_full_name() or u.username} | {u.get_role_display()} | {taux_str} | {statut}{tel}")
    return f"Personnel ({len(users)} personnes) :\n" + "\n".join(lignes)


def get_personnel_par_poste(societe, intitule_poste: str):
    """Employés occupant un poste."""
    users = User.objects.filter(entreprise=societe, role__icontains=intitule_poste)
    if not users:
        return f"Aucun employé pour le poste '{intitule_poste}'."
    lignes = [f"- {u.get_full_name()}" for u in users]
    return f"Personnel '{intitule_poste}' :\n" + "\n".join(lignes)


def get_statistiques_salaires(societe):
    """Statistiques taux horaires."""
    result = User.objects.filter(
        entreprise=societe, taux_horaire_ht__isnull=False,
    ).aggregate(
        moyenne=Avg("taux_horaire_ht"), maximum=Max("taux_horaire_ht"),
        minimum=Min("taux_horaire_ht"), nb=Count("id"),
    )
    if not result["nb"]:
        return "Aucune donnée personnel."
    return (
        f"Analyse du personnel :\n"
        f"- Effectif : {result['nb']}\n"
        f"- Taux moyen : {result['moyenne']:.2f}€/h\n"
        f"- Max : {result['maximum']:.2f}€/h\n"
        f"- Min : {result['minimum']:.2f}€/h"
    )


def _chercher_personnel(societe, terme: str):
    """
    Recherche robuste d'un membre du personnel par nom, prénom, username
    ou combinaison nom+prénom.
    """
    return _chercher_par_nom(
        User.objects.filter(entreprise=societe),
        terme,
        exact_field="username",
        fields=("last_name", "first_name", "username"),
        full_name_pair=("first_name", "last_name"),
    )


def creer_personnel(
    societe,
    nom: str,
    prenom: str,
    role: str = "ouvrier",
    telephone: str = None,
    email: str = None,
    taux_horaire_ht: str = None,
):
    """Crée un nouveau membre du personnel pour la société."""
    import re

    if not nom or not nom.strip():
        return "Le nom est obligatoire."
    if not prenom or not prenom.strip():
        return "Le prénom est obligatoire."

    nom = nom.strip()
    prenom = prenom.strip()

    if not email or not email.strip():
        return (
            "Une adresse email est requise pour créer un membre du personnel : "
            "elle sert à lui envoyer un lien sécurisé d'activation de compte. "
            "Merci de fournir l'email de la personne, ou de passer par "
            "l'interface « Personnel » pour une création sans email."
        )
    email = email.strip()

    # Validation du rôle
    roles_valides = dict(User.ROLE_CHOICES)
    role = role.lower().strip()
    if role not in roles_valides:
        return f"Rôle invalide '{role}'. Rôles possibles : {', '.join(roles_valides.keys())}."

    # Génération username unique (prenom.nom)
    base = re.sub(r"[^a-z0-9.]", "", f"{prenom}.{nom}".lower())
    username = base
    counter = 1
    while User.objects.filter(username=username).exists():
        username = f"{base}{counter}"
        counter += 1

    # Validation taux horaire
    taux = None
    if taux_horaire_ht is not None:
        try:
            taux = Decimal(taux_horaire_ht)
            if taux < 0:
                return "Le taux horaire ne peut pas être négatif."
        except Exception:
            return f"Taux horaire invalide : '{taux_horaire_ht}'."

    # Création sans mot de passe utilisable : l'utilisateur définira le sien
    # via le lien d'activation envoyé par email.
    user = User.objects.create_user(
        username=username,
        first_name=prenom,
        last_name=nom,
        email=email,
        role=role,
        entreprise=societe,
        phone_number=telephone or "",
        taux_horaire_ht=taux,
    )
    user.set_unusable_password()
    user.save(update_fields=["password"])

    from core.services.emails import send_new_member_email
    email_envoye = send_new_member_email(user, societe)

    taux_str = f"{taux:.2f}€/h" if taux else "non défini (taux du rôle)"
    reponse = (
        f"Personnel créé avec succès :\n"
        f"- Nom : {user.get_full_name()}\n"
        f"- Rôle : {roles_valides[role]}\n"
        f"- Taux horaire HT : {taux_str}\n"
        f"- Email : {email}\n"
        f"- Identifiant de connexion : {username}\n\n"
    )
    if email_envoye:
        reponse += (
            "✉️ Un email d'activation a été envoyé. "
            "Le membre pourra y choisir son mot de passe."
        )
    else:
        reponse += (
            "⚠️ L'envoi de l'email d'activation a échoué. "
            "Demandez à la personne d'utiliser « Mot de passe oublié ? » "
            "sur la page de connexion pour recevoir un nouveau lien."
        )

    return reponse


def modifier_personnel(
    societe,
    nom_ou_prenom: str,
    nouveau_nom: str = None,
    nouveau_prenom: str = None,
    telephone: str = None,
    email: str = None,
    role: str = None,
    taux_horaire_ht: str = None,
    actif: str = None,
):
    """Modifie un membre du personnel existant. Seuls les champs fournis sont mis à jour."""
    user = _chercher_personnel(societe, nom_ou_prenom)

    if not user:
        return f"Aucun membre du personnel trouvé pour '{nom_ou_prenom}'."

    modifications = []

    if nouveau_nom is not None:
        user.last_name = nouveau_nom
        modifications.append(f"Nom → {nouveau_nom}")

    if nouveau_prenom is not None:
        user.first_name = nouveau_prenom
        modifications.append(f"Prénom → {nouveau_prenom}")

    if telephone is not None:
        user.phone_number = telephone
        modifications.append(f"Téléphone → {telephone}")

    if email is not None:
        email = email.strip()
        if "@" not in email or "." not in email:
            return f"Adresse email invalide : '{email}'."
        if User.objects.filter(email=email).exclude(pk=user.pk).exists():
            return f"L'adresse email '{email}' est déjà utilisée par un autre utilisateur."
        user.email = email
        modifications.append(f"Email → {email}")

    if role is not None:
        roles_valides = dict(User.ROLE_CHOICES)
        if role not in roles_valides:
            return f"Rôle invalide '{role}'. Rôles possibles : {', '.join(roles_valides.keys())}."
        user.role = role
        modifications.append(f"Rôle → {roles_valides[role]}")

    if taux_horaire_ht is not None:
        try:
            taux = Decimal(taux_horaire_ht)
            if taux < 0:
                return "Le taux horaire ne peut pas être négatif."
            user.taux_horaire_ht = taux
            modifications.append(f"Taux horaire HT → {taux:.2f}€/h")
        except Exception:
            return f"Taux horaire invalide : '{taux_horaire_ht}'."

    if actif is not None:
        val = actif.lower() in ("true", "oui", "1", "actif")
        user.actif = val
        modifications.append(f"Statut → {'actif' if val else 'inactif'}")

    if not modifications:
        return "Aucune modification demandée."

    user.save()
    return (
        f"Personnel '{user.get_full_name() or user.username}' modifié :\n"
        + "\n".join(f"- {m}" for m in modifications)
    )


def supprimer_personnel(societe, nom_ou_prenom: str):
    """Recherche un membre du personnel et retourne ses infos pour confirmation (ne supprime PAS)."""
    user = _chercher_personnel(societe, nom_ou_prenom)

    if not user:
        return f"Aucun membre du personnel trouvé pour '{nom_ou_prenom}'."

    if not user.actif:
        return f"'{user.get_full_name() or user.username}' a déjà été supprimé de l'équipe."

    label = user.get_full_name() or user.username
    role = getattr(user, 'role', 'non défini')

    return (
        f"CONFIRMATION_REQUISE|{user.pk}|"
        f"Membre trouvé : {label} (rôle : {role}). "
        f"Demande confirmation à l'utilisateur et propose les deux options : "
        f"désactiver (retirer des listes mais conserver l'historique) ou supprimer définitivement (toutes les données liées seront perdues)."
    )


def executer_suppression_personnel(societe, user_id: int, mode: str = "desactiver"):
    """Exécute la suppression du personnel après confirmation."""
    try:
        user = User.objects.get(pk=user_id, entreprise=societe)
    except User.DoesNotExist:
        return "Membre introuvable. L'opération a été annulée."

    label = user.get_full_name() or user.username

    if mode == "supprimer":
        user.delete()
        return f"'{label}' a été supprimé définitivement. Toutes ses données associées ont été retirées."
    else:
        user.actif = False
        user.save()
        return f"'{label}' a été retiré de l'équipe. Il n'apparaîtra plus dans les listes et ne pourra plus se connecter. Son historique est conservé."


# =====================================================================
# PLANNING MATERIEL
# =====================================================================

def get_planning_engin(societe, nom_engin: str, date_specifique: str = None):
    """Planning d'un engin."""
    qs = AffectationMaterielPlanning.objects.filter(
        societe=societe, materiel__nom__icontains=nom_engin,
    ).select_related("chantier", "materiel")

    if date_specifique:
        try:
            dt = datetime.strptime(date_specifique, "%d/%m/%Y").date()
            qs = qs.filter(date=dt)
        except ValueError:
            pass

    qs = qs.order_by("date")[:20]
    if not qs:
        return f"Aucune réservation pour '{nom_engin}'."
    lignes = [f"- {p.date.strftime('%d/%m/%Y')} ({p.periode}) : {p.chantier.titre}" for p in qs]
    return f"Planning {nom_engin} :\n" + "\n".join(lignes)


def verifier_conflits_planning(societe):
    """Détecte les conflits matériel."""
    conflits = AffectationMaterielPlanning.objects.filter(societe=societe).values(
        "date", "periode", "materiel__nom"
    ).annotate(nb=Count("id")).filter(nb__gt=1)

    if not conflits:
        return "Aucun conflit de matériel."
    lignes = [f"- {c['materiel__nom']} le {c['date']} ({c['periode']}) : {c['nb']} réservations" for c in conflits]
    return "Conflits détectés :\n" + "\n".join(lignes)


def get_mouvements_materiel(societe, date_j: str):
    """Engins mobilisés pour une journée."""
    try:
        dt = datetime.strptime(date_j, "%d/%m/%Y").date()
    except ValueError:
        return "Format de date invalide."

    mouvements = AffectationMaterielPlanning.objects.filter(
        societe=societe, date=dt,
    ).select_related("materiel", "chantier")

    if not mouvements:
        return f"Aucun mouvement prévu le {date_j}."
    lignes = [f"- {m.materiel.nom} → {m.chantier.titre} ({m.periode})" for m in mouvements]
    return f"Logistique du {date_j} :\n" + "\n".join(lignes)


# =====================================================================
# PLANNING PERSONNEL
# =====================================================================

def get_agenda_personne(societe, nom_personne: str = None, date_specifique: str = None, force_user=None):
    """Emploi du temps d'un employé.

    `force_user` (optionnel) : si fourni, restreint la recherche à ce User.
    Permet à l'orchestrateur de scoper sur l'utilisateur courant (ouvrier).
    """
    if force_user is not None:
        qs = AffectationPersonnelPlanning.objects.filter(
            societe=societe, personnel=force_user
        ).select_related("chantier")
        label = force_user.get_full_name() or force_user.username
    else:
        qs = AffectationPersonnelPlanning.objects.filter(societe=societe).filter(
            Q(personnel__last_name__icontains=nom_personne) | Q(personnel__first_name__icontains=nom_personne)
        ).select_related("chantier")
        label = nom_personne

    if date_specifique:
        try:
            dt = datetime.strptime(date_specifique, "%d/%m/%Y").date()
            qs = qs.filter(date=dt)
        except ValueError:
            pass

    qs = qs.order_by("date")[:20]
    if not qs:
        return f"Aucune mission pour '{label}'."
    lignes = [f"- {p.date.strftime('%d/%m/%Y')} ({p.periode}) : {p.chantier.titre}" for p in qs]
    return f"Planning de {label} :\n" + "\n".join(lignes)


def get_equipe_sur_chantier(societe, nom_chantier: str, date_j: str, periode: str):
    """Employés sur un chantier à un moment précis."""
    try:
        dt = datetime.strptime(date_j, "%d/%m/%Y").date()
    except ValueError:
        return "Format de date invalide."

    presents = AffectationPersonnelPlanning.objects.filter(
        societe=societe, chantier__titre__icontains=nom_chantier,
        date=dt, periode__icontains=periode,
    ).select_related("personnel")

    if not presents:
        return f"Personne planifié sur '{nom_chantier}' le {date_j} ({periode})."
    noms = [p.personnel.get_full_name() for p in presents]
    return f"Équipe sur '{nom_chantier}' le {date_j} ({periode}) : " + ", ".join(noms)


def verifier_conflits_personnel(societe):
    """Doublons de planning personnel."""
    conflits = AffectationPersonnelPlanning.objects.filter(societe=societe).values(
        "date", "periode", "personnel__first_name", "personnel__last_name"
    ).annotate(nb=Count("id")).filter(nb__gt=1)

    if not conflits:
        return "Le planning est cohérent."
    lignes = [
        f"- {c['personnel__first_name']} {c['personnel__last_name']} le {c['date']} ({c['periode']}) : {c['nb']} affectations"
        for c in conflits
    ]
    return "Conflits personnel :\n" + "\n".join(lignes)


def affecter_personnel_planning(societe, nom_personne: str, nom_chantier: str, date_j: str, periode: str = "journee", note: str = ""):
    """
    Affecte un employé sur un chantier dans le planning.

    Args:
        nom_personne: Nom ou prénom de l'employé
        nom_chantier: Nom du chantier
        date_j: Date au format DD/MM/YYYY
        periode: 'matin', 'apres_midi' ou 'journee' (défaut: journee)
        note: Note optionnelle
    """
    from core.services.planning import creer_affectation_personnel

    # 1. Parser la date
    try:
        date_val = datetime.strptime(date_j, "%d/%m/%Y").date()
    except ValueError:
        return f"Format de date invalide : '{date_j}'. Utiliser DD/MM/YYYY."

    # 2. Trouver l'employé
    user = _chercher_personnel(societe, nom_personne)
    if not user:
        return f"Aucun employé trouvé pour '{nom_personne}'."
    if not user.actif:
        return f"{user.get_full_name()} est inactif et ne peut pas être affecté."

    # 3. Trouver le chantier
    clients_qs = _filtrer_clients(societe, nom_chantier)
    chantier = Chantier.objects.filter(
        entreprise=societe,
        status__in=[Chantier.STATUS_EN_COURS, Chantier.STATUS_BROUILLON],
    ).filter(
        Q(titre__icontains=nom_chantier) | Q(client__in=clients_qs)
    ).first()
    if not chantier:
        return f"Aucun chantier actif trouvé pour '{nom_chantier}'."

    # 4. Déterminer les périodes
    if periode == "journee":
        periodes = ["matin", "apres_midi"]
    elif periode in ("matin", "apres_midi"):
        periodes = [periode]
    else:
        return f"Période invalide : '{periode}'. Utiliser 'matin', 'apres_midi' ou 'journee'."

    # 5. Créer l'affectation via le service planning
    success, message, created = creer_affectation_personnel(
        societe=societe,
        chantier_id=chantier.pk,
        personnel_id=user.pk,
        date_val=date_val,
        periodes=periodes,
        note=note,
        created_by=None,
    )

    if success:
        periode_label = "la journée" if periode == "journee" else ("le matin" if periode == "matin" else "l'après-midi")
        return (
            f"{user.get_full_name()} affecté(e) sur « {chantier.titre} » "
            f"le {date_val.strftime('%d/%m/%Y')} ({periode_label}). "
            f"{message}"
        )
    return message


# =====================================================================
# PRESTATIONS (global)
# =====================================================================

def get_cout_revient_prestation(societe, nom_prestation: str):
    """Coût total théorique d'une prestation."""
    presta = Prestation.objects.filter(societe=societe, denomination__icontains=nom_prestation).first()
    if not presta:
        return f"Prestation '{nom_prestation}' non trouvée."

    total_f = sum(
        ((pf.quantite or Decimal("0")) * (pf.fourniture_base.prix_ht if pf.fourniture_base else Decimal("0")))
        for pf in PrestationFourniture.objects.filter(prestation=presta)
    )
    total_m = sum(
        ((pm.nb_h_par_j or Decimal("0")) * (pm.nb_jour or Decimal("0")) * (pm.materiel_base.taux_horaire if pm.materiel_base else Decimal("0")))
        for pm in PrestationMateriel.objects.filter(prestation=presta)
    )
    total_p = sum(
        (pp.nb_personne * (pp.nb_h_par_j or Decimal("0")) * (pp.nb_jour or Decimal("0")) * (pp.poste_base.taux_horaire if pp.poste_base else Decimal("35")))
        for pp in PrestationPersonnel.objects.filter(prestation=presta)
    )
    total = total_f + total_m + total_p
    return (
        f"Coût de revient '{presta.denomination}' :\n"
        f"- Fournitures : {total_f:.2f}€\n- Matériel : {total_m:.2f}€\n- Personnel : {total_p:.2f}€\n"
        f"Total HT : {total:.2f}€"
    )


def verifier_besoin_humain_prestation(societe, nom_prestation: str):
    """Besoin en personnel pour une prestation."""
    pp = PrestationPersonnel.objects.filter(
        prestation__societe=societe, prestation__denomination__icontains=nom_prestation,
    ).first()
    if not pp:
        return "Aucune donnée de personnel pour cette prestation."

    total_h = pp.nb_personne * float(pp.nb_h_par_j or 0) * float(pp.nb_jour or 0)
    return f"'{nom_prestation}' : {pp.nb_personne} pers. x {pp.nb_jour} jours = {total_h:.0f} heures."


def get_prestations_par_unite(societe, unite_recherchee: str):
    """Prestations facturées avec une unité."""
    prestas = Prestation.objects.filter(societe=societe, unite__icontains=unite_recherchee, is_active=True)
    if not prestas:
        return f"Aucune prestation en '{unite_recherchee}'."
    lignes = [f"- {p.denomination}" for p in prestas]
    return f"Prestations en '{unite_recherchee}' :\n" + "\n".join(lignes)


def lister_prestations(societe):
    """Liste toutes les prestations actives avec leurs prix."""
    prestas = Prestation.objects.filter(societe=societe, is_active=True).order_by('denomination')
    if not prestas.exists():
        return "Aucune prestation enregistrée."

    lignes = []
    for p in prestas:
        cout_base = p.get_cost_base()
        marge = p.get_total_marge()
        ht = cout_base + marge
        ttc = p.get_total_ttc()
        unite = p.unite or "—"
        lignes.append(
            f"- {p.denomination} ({p.code}) | Unité : {unite} | "
            f"Coût HT : {cout_base:.2f}€ | Marge : {marge:.2f}€ | "
            f"PV HT : {ht:.2f}€ | TTC : {ttc:.2f}€"
        )

    return f"Prestations ({len(lignes)}) :\n" + "\n".join(lignes)


def get_prestations_incompletes(societe):
    """Prestations sans aucune ressource liée."""
    prestas = Prestation.objects.filter(societe=societe, is_active=True)
    incompletes = []
    for p in prestas:
        if not (PrestationFourniture.objects.filter(prestation=p).exists()
                or PrestationMateriel.objects.filter(prestation=p).exists()
                or PrestationPersonnel.objects.filter(prestation=p).exists()):
            incompletes.append(f"- {p.denomination} (ID: {p.pk})")
    if not incompletes:
        return "Toutes les prestations sont renseignées."
    return "Prestations vides :\n" + "\n".join(incompletes[:20])

def _generer_code_prestation(societe):
    """
    Génère un code unique pour une prestation.
    Format : P0001, P0002, etc.
    On cherche le dernier code "P00XX" existant et on incrémente.
    """
    import re
    codes = Prestation.objects.filter(
        societe=societe,
        code__regex=r'^P\d+$',
    ).values_list("code", flat=True)

    max_num = 0
    for c in codes:
        match = re.match(r'^P(\d+)$', c)
        if match:
            num = int(match.group(1))
            if num > max_num:
                max_num = num

    return f"P{max_num + 1:04d}"


def ajouter_prestation(societe, new_prestation: str, new_unite, new_quantite):
    """Ajouter une prestation avec un code auto-généré."""
    try:
        presta_existe = Prestation.objects.filter(
            societe=societe,
            denomination__iexact=new_prestation,
        ).exists()

        if presta_existe:
            return f"Il y a déjà une prestation '{new_prestation}' dans la base."

        code = _generer_code_prestation(societe)

        nouvelle_presta = Prestation.objects.create(
            societe=societe,
            code=code,
            denomination=new_prestation,
            unite=new_unite,
            quantite=new_quantite,
        )

        return (
            f"Prestation '{nouvelle_presta.denomination}' ajoutée au catalogue "
            f"avec le code {nouvelle_presta.code}. "
            f"Le prix est à 0€ car il se calcule automatiquement à partir des composantes "
            f"(personnel, matériel, fournitures). Rendez-vous sur la page de la prestation "
            f"pour ajouter ces éléments et définir le prix."
        )

    except Exception as e:
        return f"Erreur lors de la création : {str(e)}."


def delete_prestation(societe, denomination: str):
    """Archiver une prestation existante (soft delete)."""
    try:
        presta = Prestation.objects.filter(
            societe=societe,
            denomination__iexact=denomination,
            is_active=True,
        ).first()

        if not presta:
            return f"Prestation '{denomination}' introuvable ou déjà archivée."

        presta.is_active = False
        presta.save(update_fields=["is_active"])
        return f"La prestation '{presta.denomination}' (code {presta.code}) a bien été archivée."

    except Exception as e:
        return f"Erreur lors de l'archivage de '{denomination}' : {str(e)}"

# =====================================================================
# PRIX
# =====================================================================

def get_prix_ttc_article(societe, nom_article: str):
    """Prix TTC d'un article."""
    p = Prix.objects.filter(societe=societe, nom__icontains=nom_article).first()
    if not p:
        return f"Article '{nom_article}' non trouvé."
    tva_coef = p.tva or Decimal("0.20")
    ttc = p.prix_unitaire_ht * (1 + tva_coef)
    return f"{p.nom} : {p.prix_unitaire_ht:.2f}€ HT, TVA {tva_coef * 100:.0f}%, TTC {ttc:.2f}€ / {p.unite}."


def get_articles_par_tva(societe, taux: float):
    """Articles par taux de TVA."""
    articles = Prix.objects.filter(societe=societe, tva=Decimal(str(taux)))
    if not articles:
        return f"Aucun article au taux de {taux * 100}%."
    lignes = [f"- {p.nom} ({p.prix_unitaire_ht}€/{p.unite})" for p in articles]
    return f"Articles TVA {taux * 100}% :\n" + "\n".join(lignes)


def estimer_cout_volume(societe, nom_article: str, quantite: float):
    """Coût total HT et TTC pour une quantité."""
    p = Prix.objects.filter(societe=societe, nom__icontains=nom_article).first()
    if not p:
        return "Article introuvable."
    qte = Decimal(str(quantite))
    ht = p.prix_unitaire_ht * qte
    tva = ht * (p.tva or Decimal("0.20"))
    return f"{quantite} {p.unite} de {p.nom} : {ht:.2f}€ HT + {tva:.2f}€ TVA = {ht + tva:.2f}€ TTC."


# =====================================================================
# MAIN D'OEUVRE (RoleTarif)
# =====================================================================

def get_tarif_facturation_role(societe, nom_role: str, nb_heures: float = 1.0):
    """Montant à facturer pour un rôle."""
    rt = RoleTarif.objects.filter(societe=societe, role__icontains=nom_role, actif=True).first()
    if not rt:
        return f"Rôle '{nom_role}' non trouvé ou inactif."
    total_ht = rt.taux_horaire_ht * Decimal(str(nb_heures))
    total_ttc = total_ht * (1 + rt.tva / 100)
    return f"'{rt.role}' ({nb_heures}h) : {total_ht:.2f}€ HT, {total_ttc:.2f}€ TTC (TVA {rt.tva}%)."


def get_marge_horaire_role(societe, nom_employe: str):
    """Marge brute horaire d'un employé."""
    user = _chercher_personnel(societe, nom_employe)
    if not user:
        return f"Employé '{nom_employe}' non trouvé."

    tarif = RoleTarif.objects.filter(societe=societe, role__icontains=user.role, actif=True).first()
    if not tarif:
        return f"Aucun tarif pour le poste '{user.role}'."

    cout_h = user.taux_horaire_ht or Decimal("0")
    vente_h = tarif.taux_horaire_ht
    marge = vente_h - cout_h
    return f"{user.get_full_name()} ({user.role}) : Coût {cout_h}€, Facturé {vente_h}€, Marge {marge}€/h."


def verifier_anomalies_tarifs(societe):
    """Rôles actifs avec tarif à 0."""
    anomalies = RoleTarif.objects.filter(societe=societe, actif=True, taux_horaire_ht__lte=Decimal("0"))
    if not anomalies:
        return "Tous les tarifs sont corrects."
    lignes = [f"- '{r.role}' est actif mais tarif = 0€ !" for r in anomalies]
    return "Anomalies tarifaires :\n" + "\n".join(lignes)


# =====================================================================
# SAISIE HEURES
# =====================================================================

def get_total_paniers_repas(societe, nom_personnel: str = None, mois: str = None):
    """Nombre de paniers repas."""
    qs = SaisieHeure.objects.filter(chantier__entreprise=societe, repas="panier")
    if nom_personnel:
        qs = qs.filter(
            Q(personnel__last_name__icontains=nom_personnel) | Q(personnel__first_name__icontains=nom_personnel)
        )
    if mois:
        try:
            qs = qs.filter(date__month=int(mois))
        except ValueError:
            pass
    cible = nom_personnel or "toute l'équipe"
    return f"Paniers repas pour {cible} : {qs.count()}."


def get_cout_humain_chantier(societe, nom_chantier: str):
    """Coût total des heures sur un chantier."""
    result = SaisieHeure.objects.filter(
        chantier__entreprise=societe, chantier__titre__icontains=nom_chantier,
    ).aggregate(total=Sum("total_ht_snapshot"), nb=Count("id"))

    if not result["nb"]:
        return f"Aucune saisie pour '{nom_chantier}'."
    total = result["total"] or Decimal("0")
    return f"Coût salarial '{nom_chantier}' : {total:.2f}€ HT ({result['nb']} sessions)."


def verifier_anomalies_saisie_heures(societe):
    """Détecte les incohérences heures x taux != total."""
    saisies = SaisieHeure.objects.filter(
        chantier__entreprise=societe,
        taux_horaire_ht_snapshot__isnull=False, total_ht_snapshot__isnull=False,
    )[:100]

    anomalies = []
    for s in saisies:
        calcule = s.heures * s.taux_horaire_ht_snapshot
        if abs(calcule - s.total_ht_snapshot) > Decimal("0.01"):
            nom = s.personnel.get_full_name() if s.personnel else "?"
            anomalies.append(f"- ID {s.pk} ({nom}) : {s.heures}h x {s.taux_horaire_ht_snapshot}€ != {s.total_ht_snapshot}€")

    if not anomalies:
        return "Toutes les saisies sont cohérentes."
    return "Erreurs détectées :\n" + "\n".join(anomalies)


# =====================================================================
# TACHES
# =====================================================================

def get_taches_par_utilisateur(societe, nom_utilisateur: str = None, force_user=None):
    """Tâches assignées à une personne.

    `force_user` (optionnel) : si fourni, restreint la recherche à ce User.
    Permet à l'orchestrateur de scoper sur l'utilisateur courant (ouvrier).
    """
    if force_user is not None:
        taches = Task.objects.filter(
            assigned_to=force_user, assigned_to__entreprise=societe
        )
        label = force_user.get_full_name() or force_user.username
    else:
        taches = Task.objects.filter(assigned_to__entreprise=societe).filter(
            Q(assigned_to__last_name__icontains=nom_utilisateur) | Q(assigned_to__first_name__icontains=nom_utilisateur)
        )
        label = nom_utilisateur

    if not taches:
        return f"Aucune tâche pour {label}."
    lignes = [f"- {t.title} (Créée le {t.created_at.strftime('%d/%m/%Y')})" for t in taches]
    return f"Tâches de {label} :\n" + "\n".join(lignes)


def get_taches_non_assignees(societe):
    """Tâches sans responsable."""
    taches = Task.objects.filter(assigned_to__isnull=True)
    if not taches:
        return "Toutes les tâches sont assignées."
    lignes = [f"- {t.title} (ID: {t.pk})" for t in taches]
    return "Tâches sans responsable :\n" + "\n".join(lignes)


def chercher_tache(societe, mot_cle: str):
    """Recherche de tâche par mot-clé."""
    taches = Task.objects.filter(title__icontains=mot_cle)
    if not taches:
        return f"Aucune tâche contenant '{mot_cle}'."
    lignes = []
    for t in taches:
        assigne = t.assigned_to.get_full_name() if t.assigned_to else "Personne"
        lignes.append(f"- {t.title} [→ {assigne}]")
    return f"Résultats pour '{mot_cle}' :\n" + "\n".join(lignes)


# =====================================================================
# TAXES
# =====================================================================

def get_valeur_taxe(societe, nom_taxe: str):
    """Valeur d'une taxe."""
    taxe = Taxe.objects.filter(societe=societe, nom__icontains=nom_taxe).first()
    if not taxe:
        return f"Taxe '{nom_taxe}' non trouvée. Taux par défaut : 20%."
    return f"'{taxe.nom}' : {taxe.valeur_taxe}%."


def ventiler_montant_ttc(societe, montant_ttc: float, nom_taxe: str = "TVA 20%"):
    """Décompose TTC en HT + TVA."""
    taxe = Taxe.objects.filter(societe=societe, nom__icontains=nom_taxe).first()
    taux = float(taxe.valeur_taxe) / 100 if taxe else 0.20
    ht = montant_ttc / (1 + taux)
    tva = montant_ttc - ht
    return f"Ventilation : {montant_ttc:.2f}€ TTC = {ht:.2f}€ HT + {tva:.2f}€ TVA ({taux * 100:.0f}%)."


def suggerer_taxe_par_activite(societe, description_travaux: str):
    """Suggère la TVA selon les mots-clés."""
    mots_entretien = ["tonte", "taille", "elagage", "entretien", "nettoyage"]
    for mot in mots_entretien:
        if mot in _norm(description_travaux):
            return "TVA 20% — Entretien = taux plein."
    return "TVA 10% — Aménagement = taux réduit possible (sous conditions)."


# =====================================================================
# TRESORERIE
# =====================================================================

def get_solde_facture(societe, id_facture: str):
    """Solde et montants HT/TTC d'une facture (brouillons inclus).

    Accepte un numéro complet (FA-2026-0007), un fragment, le pk numérique
    ou un nom de client. Pour un brouillon, les montants sont recalculés à
    la volée depuis les lignes (les champs BDD valent 0 jusqu'à l'émission).
    """
    terme = (id_facture or "").strip()
    qs = Facture.objects.filter(societe=societe).select_related("client").prefetch_related("lignes")

    # 1) Match exact / partiel sur le numéro (brouillons exclus de fait : numero=None)
    facture = qs.filter(numero__icontains=terme).first()

    # 2) Fallback pk numérique — couvre les brouillons cités par leur ID interne
    if not facture and terme.isdigit():
        facture = qs.filter(pk=int(terme)).first()

    # 3) Fallback nom de client — utile pour les brouillons (pas de numéro).
    # Recherche multi-champs (nom, prenom, raison_sociale, "Sophie Martin"...)
    # via _filtrer_clients pour éviter de manquer un client identifié par son
    # prénom ou par un nom complet "Prénom Nom".
    if not facture:
        clients_qs = _filtrer_clients(societe, terme)
        candidats = list(
            qs.filter(client__in=clients_qs).order_by("-date_emission")[:2]
        )
        if len(candidats) == 1:
            facture = candidats[0]
        elif len(candidats) > 1:
            return (
                f"Plusieurs factures correspondent à '{terme}'. "
                "Précisez le numéro (FA-AAAA-NNNN) ou utilisez get_factures_client."
            )

    if not facture:
        return "Facture introuvable."

    numero, ht, _tva, ttc = _montants_facture(facture)
    total_paye = Paiement.objects.filter(facture=facture).aggregate(total=Sum("montant"))["total"] or Decimal("0")
    reste = ttc - total_paye

    if facture.statut == "brouillon":
        etat = "BROUILLON (non émise, montants provisoires depuis les lignes)"
    else:
        etat = "Soldée" if reste <= 0 else f"Reste {reste:.2f}€"

    return (
        f"Facture {numero} ({facture.client.nom}) [{facture.statut.upper()}] : "
        f"{ht:.2f}€ HT / {ttc:.2f}€ TTC, payé {total_paye:.2f}€ → {etat}."
    )


def get_encaissements_par_periode(societe, mois: str, annee: str):
    """Total paiements reçus sur une période."""
    try:
        total = Paiement.objects.filter(
            facture__societe=societe, date_paiement__month=int(mois), date_paiement__year=int(annee),
        ).aggregate(total=Sum("montant"))["total"] or Decimal("0")
    except (ValueError, TypeError):
        return "Format invalide."
    return f"Encaissements {mois}/{annee} : {total:.2f}€."


# =====================================================================
# RH
# =====================================================================

def get_alertes_contrats(societe, jours_prev: int = 30):
    """Employés CDD à surveiller."""
    details = PersonnelDetails.objects.filter(personnel__societe=societe, type_contrat="CDD")
    if not details:
        return "Aucun contrat CDD enregistré."
    lignes = [f"- {d.nom} {d.prenom} ({d.type_contrat})" for d in details]
    return "Contrats CDD :\n" + "\n".join(lignes)


def get_contact_urgence_employe(societe, nom_employe: str):
    """Infos de contact d'un employé."""
    user = _chercher_personnel(societe, nom_employe)
    if not user:
        return "Employé non trouvé."

    detail = PersonnelDetails.objects.filter(nom__icontains=nom_employe).first()
    info = f"{user.get_full_name()} :\n- Rôle : {user.role}\n- Tél : {user.phone_number or 'Non renseigné'}"
    if detail:
        info += f"\n- Contrat : {detail.type_contrat}\n- Heures/semaine : {detail.heures_hebdo}h"
    return info


# =====================================================================
# CATÉGORIES D'ÉTUDE DE COÛT
# =====================================================================

def lister_categories_edc(societe):
    """Liste toutes les catégories d'étude de coût actives."""
    cats = CategorieEtudeCout.objects.filter(societe=societe, is_active=True).order_by('ordre', 'nom')
    if not cats.exists():
        return "Aucune catégorie d'étude de coût enregistrée."
    lignes = [f"- {c.nom} (ordre : {c.ordre}, ID : {c.pk})" for c in cats]
    return f"Catégories d'étude de coût ({len(lignes)}) :\n" + "\n".join(lignes)


def modifier_categorie_edc(societe, nom_actuel: str, nouveau_nom: str = None, ordre: int = None):
    """Modifie une catégorie d'étude de coût existante."""
    cat = CategorieEtudeCout.objects.filter(societe=societe, is_active=True, nom__icontains=nom_actuel).first()
    if not cat:
        return f"Catégorie '{nom_actuel}' non trouvée."

    modifications = []
    if nouveau_nom is not None:
        # Vérifier unicité
        if CategorieEtudeCout.objects.filter(societe=societe, nom__iexact=nouveau_nom).exclude(pk=cat.pk).exists():
            return f"Une catégorie '{nouveau_nom}' existe déjà."
        cat.nom = nouveau_nom
        modifications.append(f"Nom → {nouveau_nom}")

    if ordre is not None:
        cat.ordre = ordre
        modifications.append(f"Ordre → {ordre}")

    if not modifications:
        return "Aucune modification demandée."

    cat.save()
    return f"Catégorie '{cat.nom}' modifiée :\n" + "\n".join(f"- {m}" for m in modifications)


def supprimer_categorie_edc(societe, nom_categorie: str):
    """Désactive (soft delete) une catégorie d'étude de coût."""
    cat = CategorieEtudeCout.objects.filter(societe=societe, is_active=True, nom__icontains=nom_categorie).first()
    if not cat:
        return f"Catégorie '{nom_categorie}' non trouvée."

    cat.is_active = False
    cat.save()
    return f"Catégorie '{cat.nom}' supprimée."


# =====================================================================
# UNITÉS DE MESURE
# =====================================================================

def lister_unites(societe):
    """Liste toutes les unités de mesure disponibles (globales + privées de la société)."""
    unites = Unit.objects.filter(
        Q(entreprise=societe) | Q(entreprise__isnull=True),
        is_active=True,
    ).order_by('label')
    if not unites.exists():
        return "Aucune unité de mesure enregistrée."
    lignes = []
    for u in unites:
        scope = "globale" if u.entreprise is None else "privée"
        cat = f" [{u.category}]" if u.category else ""
        lignes.append(f"- {u.label} ({u.slug}){cat} — {scope} (ID : {u.pk})")
    return f"Unités de mesure ({len(lignes)}) :\n" + "\n".join(lignes)


def creer_unite(societe, label: str, category: str = ""):
    """Crée une nouvelle unité de mesure privée pour la société."""
    label = (label or "").strip()
    if not label:
        return "Précisez le label de l'unité (ex : 'inches', 'palette', 'sac')."

    slug = Unit.normalize_slug(label)
    if not slug:
        return f"Le label '{label}' ne permet pas de générer un identifiant valide."

    existante = Unit.objects.filter(
        Q(entreprise=societe) | Q(entreprise__isnull=True),
        slug=slug,
        is_active=True,
    ).first()
    if existante:
        scope = "globale" if existante.entreprise_id is None else "privée"
        return f"L'unité '{existante.label}' ({scope}) existe déjà avec le slug '{slug}'."

    category = (category or "").strip().lower()
    categories_valides = {"longueur", "surface", "volume", "masse", "pièce", "piece", "temps", "autre", ""}
    if category not in categories_valides:
        return (
            f"Catégorie '{category}' invalide. "
            "Valeurs acceptées : longueur, surface, volume, masse, pièce, temps, autre."
        )
    if category == "piece":
        category = "pièce"

    unite = Unit.objects.create(
        entreprise=societe,
        label=label,
        slug=slug,
        category=category,
    )
    cat_txt = f" [{unite.category}]" if unite.category else ""
    return f"Unité '{unite.label}' (slug : {unite.slug}){cat_txt} créée (ID : {unite.pk})."


def modifier_unite(societe, label_actuel: str, nouveau_label: str = None, category: str = None):
    """Modifie une unité de mesure privée de la société."""
    unite = Unit.objects.filter(entreprise=societe, is_active=True, label__icontains=label_actuel).first()
    if not unite:
        return f"Unité privée '{label_actuel}' non trouvée (seules les unités privées de votre société sont modifiables)."

    modifications = []
    if nouveau_label is not None:
        new_slug = Unit.normalize_slug(nouveau_label)
        if Unit.objects.filter(entreprise=societe, slug=new_slug).exclude(pk=unite.pk).exists():
            return f"Une unité avec le slug '{new_slug}' existe déjà."
        unite.label = nouveau_label
        unite.slug = new_slug
        modifications.append(f"Label → {nouveau_label} (slug : {new_slug})")

    if category is not None:
        unite.category = category
        modifications.append(f"Catégorie → {category}")

    if not modifications:
        return "Aucune modification demandée."

    unite.save()
    return f"Unité '{unite.label}' modifiée :\n" + "\n".join(f"- {m}" for m in modifications)


def supprimer_unite(societe, label_unite: str):
    """Désactive (soft delete) une unité de mesure privée de la société."""
    unite = Unit.objects.filter(entreprise=societe, is_active=True, label__icontains=label_unite).first()
    if not unite:
        return f"Unité privée '{label_unite}' non trouvée (seules les unités privées de votre société sont supprimables)."

    if unite.is_system:
        return f"L'unité '{unite.label}' est une unité système et ne peut pas être supprimée."

    unite.is_active = False
    unite.save()
    return f"Unité '{unite.label}' supprimée."


# =====================================================================
# MODIFICATION EDC + GENERATION DEVIS (chatbot)
# =====================================================================

def creer_etude_de_cout(societe, denomination: str, client: str = "", description: str = "", adresse: str = ""):
    """
    Crée une nouvelle étude de coût (EDC) vide.

    Le nom du client est résolu via _chercher_client ; s'il n'est pas
    trouvé, l'étude est créée sans FK client mais avec `nom_client` renseigné
    pour que l'utilisateur puisse le rattacher manuellement ensuite.
    """
    try:
        denomination = (denomination or "").strip()
        if not denomination:
            return "Précisez la dénomination de l'étude de coût."

        client_obj = _chercher_client(societe, client) if client else None

        etude = EtudeDeCout.objects.create(
            societe=societe,
            denomination=denomination,
            description=description or "",
            adresse=adresse or "",
            client=client_obj,
            nom_client=client_obj.nom if client_obj else (client or ""),
        )

        if client_obj:
            client_info = f" liée au client {client_obj.nom}"
        elif client:
            client_info = f" (client '{client}' non trouvé, à rattacher manuellement)"
        else:
            client_info = ""
        return f"Étude de coût '{denomination}' créée (ID: {etude.pk}){client_info}."

    except Exception as e:
        return f"Erreur lors de la création de l'étude de coût : {str(e)}"


def _resume_devis_lies(etude) -> str:
    """Résumé court du / des devis liés à une étude, pour les listings.

    Sert à lever l'ambiguïté quand un client a plusieurs études : sans cette
    info, le LLM ne distingue pas une EDC brouillon (sans devis) d'une EDC
    avec devis généré, et confond les deux dans ses réponses (ex. il propose
    de « télécharger le devis » d'une EDC qui n'en a pas, ou inversement il
    régénère un devis sur la mauvaise EDC). On formule volontairement « aucun
    devis généré » plutôt que « brouillon » : un brouillon de Devis
    est un Devis non validé, alors qu'une EDC sans Devis lié n'a tout
    simplement pas encore d'objet Devis associé.
    """
    devis_list = list(etude.devis_lies.all().order_by("-date_creation"))
    total = len(devis_list)
    if total == 0:
        return "aucun devis généré"
    if total == 1:
        d = devis_list[0]
        statut = "validé" if d.valide else "en attente"
        return f"devis {d.reference} ({statut})"
    valides = sum(1 for d in devis_list if d.valide)
    en_attente = total - valides
    parts = []
    if valides:
        parts.append(f"{valides} validé{'s' if valides > 1 else ''}")
    if en_attente:
        parts.append(f"{en_attente} en attente")
    return f"{total} devis ({', '.join(parts)})"


def _chercher_etude(societe, nom_etude: str):
    """
    Retourne (etude, message_erreur).
    - etude = EtudeDeCout unique si un seul match actif
    - sinon etude=None et message_erreur décrit la situation
    """
    terme = (nom_etude or "").strip()
    if not terme:
        return None, "Précisez le nom de l'étude."

    qs = EtudeDeCout.objects.filter(
        societe=societe,
        is_active=True,
        denomination__icontains=terme,
    ).prefetch_related("devis_lies").order_by("-date_creation")

    total = qs.count()
    if total == 0:
        return None, f"Aucune étude active trouvée pour '{terme}'."
    if total > 1:
        lignes = [f"{total} études correspondent à '{terme}' :"]
        for e in qs[:10]:
            client_nom = e.client.nom if e.client else (e.nom_client or "N/A")
            # Statut devis explicite pour distinguer une EDC brouillon (sans
            # devis) d'une EDC avec devis généré sur le même client.
            lignes.append(
                f"- {e.denomination} (client : {client_nom}, {_resume_devis_lies(e)})"
            )
        lignes.append("Précisez le nom exact.")
        return None, "\n".join(lignes)
    return qs.first(), None


def _chercher_taxe(societe, valeur) -> "tuple[Taxe | None, str | None]":
    """
    Retourne (taxe, erreur). Recherche une Taxe de la société par valeur
    (ex. 20, '10', '5.5', '5,5') ou par nom.
    """
    if valeur is None:
        return None, "Précisez le taux de TVA."
    terme = str(valeur).strip().replace(",", ".").rstrip("%").strip()
    if not terme:
        return None, "Précisez le taux de TVA."

    qs = Taxe.objects.filter(societe=societe)
    taxe = None
    try:
        val = Decimal(terme)
        taxe = qs.filter(valeur_taxe=val).order_by("pk").first()
    except Exception:
        pass
    if taxe is None:
        taxe = qs.filter(nom__icontains=terme).first()
    if taxe is None:
        dispo = ", ".join(
            f"{t.valeur_taxe}%" for t in qs.order_by("valeur_taxe")
        ) or "aucune"
        return None, f"Aucune TVA à '{terme}' dans la société. Taux disponibles : {dispo}."
    return taxe, None


def modifier_ligne_etude(societe, nom_etude: str, nom_prestation: str,
                         quantite=None, prix_override=None, tva=None):
    """
    Modifie la quantité, le prix unitaire HT forcé et/ou le taux de TVA
    d'une ligne de prestation dans une étude de coût.

    - quantite : nouvelle quantité (entier positif). Optionnel.
    - prix_override : nouveau PU HT forcé (Decimal). Passer la chaîne "reset"
      ou 0 pour retirer l'override et revenir au tarif standard de la
      prestation. Optionnel.
    - tva : nouveau taux de TVA pour cette ligne (ex. 20, '10', '5.5').
      Passer 'reset' pour retirer la TVA spécifique à la ligne. Optionnel.
    """
    etude, erreur = _chercher_etude(societe, nom_etude)
    if erreur:
        return erreur

    terme_p = (nom_prestation or "").strip()
    if not terme_p:
        return "Précisez le nom de la prestation à modifier."

    lignes_qs = EtudeDeCoutPrestation.objects.filter(
        etude=etude,
        prestation__denomination__icontains=terme_p,
    ).select_related("prestation")

    total = lignes_qs.count()
    if total == 0:
        return (
            f"Aucune prestation '{terme_p}' dans l'étude '{etude.denomination}'."
        )
    if total > 1:
        noms = [f"- {l.prestation.denomination}" for l in lignes_qs[:10]]
        return (
            f"Plusieurs prestations correspondent à '{terme_p}' dans "
            f"'{etude.denomination}' :\n" + "\n".join(noms) +
            "\nPrécisez le nom exact."
        )

    ligne = lignes_qs.first()
    modifications = []

    if quantite is not None:
        try:
            q = int(quantite)
        except (TypeError, ValueError):
            return f"Quantité invalide : '{quantite}'."
        if q < 1:
            return "La quantité doit être un entier supérieur ou égal à 1."
        ancienne = ligne.quantite
        ligne.quantite = q
        modifications.append(f"quantité : {ancienne} → {q}")

    if prix_override is not None:
        if isinstance(prix_override, str) and prix_override.strip().lower() in ("reset", "standard", "defaut", "aucun", ""):
            if ligne.prix_unitaire_ht_override is not None:
                ligne.prix_unitaire_ht_override = None
                modifications.append("prix forcé : retiré (tarif standard)")
        else:
            try:
                prix = Decimal(str(prix_override))
            except Exception:
                return f"Prix invalide : '{prix_override}'."
            if prix < 0:
                return "Le prix ne peut pas être négatif."
            if prix == 0:
                ligne.prix_unitaire_ht_override = None
                modifications.append("prix forcé : retiré (tarif standard)")
            else:
                ancien = ligne.prix_unitaire_ht_override
                ligne.prix_unitaire_ht_override = prix
                ancien_str = f"{ancien}€" if ancien is not None else "standard"
                modifications.append(f"prix forcé HT : {ancien_str} → {prix}€")

    if tva is not None:
        if isinstance(tva, str) and tva.strip().lower() in ("reset", "standard", "defaut", "aucun", ""):
            if ligne.taxe is not None:
                ancienne = f"{ligne.taxe.valeur_taxe}%"
                ligne.taxe = None
                modifications.append(f"TVA : {ancienne} → par défaut")
        else:
            taxe_obj, err = _chercher_taxe(societe, tva)
            if err:
                return err
            ancienne = f"{ligne.taxe.valeur_taxe}%" if ligne.taxe else "par défaut"
            ligne.taxe = taxe_obj
            modifications.append(f"TVA : {ancienne} → {taxe_obj.valeur_taxe}%")

    if not modifications:
        return "Aucune modification demandée (précisez quantité, prix_override et/ou tva)."

    ligne.save()
    return (
        f"Prestation '{ligne.prestation.denomination}' mise à jour dans "
        f"l'étude '{etude.denomination}' :\n"
        + "\n".join(f"- {m}" for m in modifications)
        + "\nVous pouvez maintenant régénérer le devis associé."
    )


def modifier_infos_etude(societe, nom_etude: str, nouveau_client: str = None,
                         nouvelle_denomination: str = None, description: str = None,
                         adresse: str = None):
    """
    Modifie les informations générales d'une étude de coût :
    client rattaché, dénomination, description, adresse. Seuls les champs
    fournis sont mis à jour.
    """
    etude, erreur = _chercher_etude(societe, nom_etude)
    if erreur:
        return erreur

    modifications = []

    if nouveau_client is not None and str(nouveau_client).strip() != "":
        terme = str(nouveau_client).strip()
        if terme.lower() in ("reset", "aucun", "supprimer"):
            ancien = etude.client.nom if etude.client else (etude.nom_client or "aucun")
            etude.client = None
            etude.nom_client = ""
            modifications.append(f"client : {ancien} → aucun")
        else:
            client_obj = _chercher_client(societe, terme)
            if not client_obj:
                return f"Aucun client trouvé pour '{terme}'. L'étude n'a pas été modifiée."
            ancien = etude.client.nom if etude.client else (etude.nom_client or "aucun")
            etude.client = client_obj
            etude.nom_client = client_obj.nom
            modifications.append(f"client : {ancien} → {client_obj.nom}")

    if nouvelle_denomination is not None and str(nouvelle_denomination).strip():
        ancienne = etude.denomination
        etude.denomination = str(nouvelle_denomination).strip()
        modifications.append(f"dénomination : {ancienne} → {etude.denomination}")

    if description is not None:
        etude.description = str(description)
        modifications.append("description mise à jour")

    if adresse is not None:
        etude.adresse = str(adresse)
        modifications.append(f"adresse : {etude.adresse or 'vide'}")

    if not modifications:
        return "Aucune modification demandée (précisez nouveau_client, nouvelle_denomination, description ou adresse)."

    etude.save()
    return (
        f"Étude '{etude.denomination}' mise à jour :\n"
        + "\n".join(f"- {m}" for m in modifications)
        + "\nVous pouvez maintenant régénérer le devis associé."
    )


def ajouter_prestation_a_etude(societe, nom_etude: str, nom_prestation: str, quantite=1):
    """
    Ajoute une prestation du catalogue comme nouvelle ligne dans une étude de
    coût existante. La quantité par défaut est 1. Si la prestation existe déjà
    dans l'étude, on renvoie un message d'avertissement sans doublonner.
    """
    etude, erreur = _chercher_etude(societe, nom_etude)
    if erreur:
        return erreur

    terme_p = (nom_prestation or "").strip()
    if not terme_p:
        return "Précisez le nom de la prestation à ajouter."

    presta_qs = Prestation.objects.filter(
        societe=societe,
        is_active=True,
        denomination__icontains=terme_p,
    ).order_by("denomination")

    total = presta_qs.count()
    if total == 0:
        return f"Aucune prestation active trouvée pour '{terme_p}'."
    if total > 1:
        noms = [f"- {p.denomination}" for p in presta_qs[:10]]
        return (
            f"Plusieurs prestations correspondent à '{terme_p}' :\n"
            + "\n".join(noms)
            + "\nPrécisez le nom exact."
        )
    prestation = presta_qs.first()

    try:
        q = int(quantite) if quantite is not None else 1
    except (TypeError, ValueError):
        return f"Quantité invalide : '{quantite}'."
    if q < 1:
        return "La quantité doit être un entier supérieur ou égal à 1."

    if EtudeDeCoutPrestation.objects.filter(etude=etude, prestation=prestation).exists():
        return (
            f"La prestation '{prestation.denomination}' est déjà présente dans "
            f"l'étude '{etude.denomination}'. Utilise 'modifier_ligne_etude' "
            f"pour ajuster sa quantité ou son prix."
        )

    ligne = EtudeDeCoutPrestation.objects.create(
        etude=etude,
        prestation=prestation,
        quantite=q,
        categorie=prestation.categorie,
    )

    return (
        f"Prestation '{prestation.denomination}' (qté {ligne.quantite}) ajoutée "
        f"à l'étude '{etude.denomination}'. Vous pouvez maintenant régénérer le "
        f"devis associé."
    )


def supprimer_etude_de_cout(societe, nom_etude: str):
    """
    Recherche une étude de coût et retourne ses infos pour confirmation
    (ne supprime PAS). Mirror du pattern supprimer_client.
    """
    etude, erreur = _chercher_etude(societe, nom_etude)
    if erreur:
        return erreur

    client_nom = etude.client.nom if etude.client else (etude.nom_client or "sans client")
    return (
        f"CONFIRMATION_REQUISE|{etude.pk}|"
        f"Étude trouvée : '{etude.denomination}' (client : {client_nom}, "
        f"ID {etude.pk}). Demande confirmation à l'utilisateur avant de supprimer."
    )


def executer_suppression_etude_de_cout(societe, etude_id: int):
    """Archive définitivement une étude de coût après confirmation (soft delete)."""
    try:
        etude = EtudeDeCout.objects.get(pk=etude_id, societe=societe)
    except EtudeDeCout.DoesNotExist:
        return "Étude de coût introuvable. La suppression a été annulée."

    label = etude.denomination
    etude.is_active = False
    etude.save(update_fields=["is_active"])
    return f"Étude de coût '{label}' archivée. Elle reste récupérable depuis la page Archives."


def generer_devis_depuis_etude(societe, nom_etude: str):
    """
    Récupère (ou crée) le devis lié à une étude de coût et prépare son
    téléchargement.

    Retourne 'TROUVE|<devis_pk>|<texte>' pour que la vue stocke l'id en
    session et permette au flux 'confirmer_telechargement' existant de
    déclencher le PDF.
    """
    from datetime import date as _date

    etude, erreur = _chercher_etude(societe, nom_etude)
    if erreur:
        return erreur

    devis = (
        Devis.objects.filter(societe=societe, etude=etude)
        .order_by("-date_creation")
        .first()
    )
    cree = False
    if devis is None:
        ref = f"EDC-{etude.id}-{_date.today().strftime('%Y%m%d')}"
        devis = Devis.objects.create(
            societe=societe,
            etude=etude,
            client=etude.client,
            reference=ref,
            date_creation=timezone.now().date(),
        )
        cree = True

    nb_lignes = etude.etude_prestations.count()
    client_nom = (
        etude.client.nom if etude.client else (etude.nom_client or "Sans client")
    )
    action = "créé" if cree else "prêt à être régénéré"
    texte = (
        f"Devis [{devis.reference}] {action} pour l'étude '{etude.denomination}' "
        f"({client_nom}, {nb_lignes} prestation(s)). "
        f"Souhaitez-vous télécharger le PDF ?"
    )
    return f"TROUVE|{devis.pk}|{texte}"


