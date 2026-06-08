# core/services/chatbot_orchestrator.py
# ============================================================
# Orchestrateur du chatbot :
# - Sélection du modèle OpenAI (gpt-4o vs gpt-4o-mini)
# - Prompt système
# - Boucle de tool-calling avec gestion des confirmations
#   (suppression client/personnel/EDC, téléchargement devis, RAG…)
#
# Cette couche ne dépend PAS d'un objet Django Request.
# Elle reçoit l'état de session sous forme de dict-like mutable
# (session_state), ce qui la rend testable hors Django.
# ============================================================

import json
import logging
import re
import time
from datetime import date

from django.apps import apps
from django.urls import reverse
from django.utils.formats import date_format

from openai import OpenAI

from core.models import Devis
from core.utils.decorators import audit_tool_call
from core.services.chatbot_functions import (
    _norm,
    _filtrer_clients,
    supprimer_client as _supprimer_client,
    executer_suppression_client as _executer_suppression_client,
    supprimer_personnel as _supprimer_personnel,
    executer_suppression_personnel as _executer_suppression_personnel,
    supprimer_etude_de_cout as _supprimer_etude_de_cout,
    executer_suppression_etude_de_cout as _executer_suppression_etude_de_cout,
    telecharger_devis as _telecharger_devis,
    generer_devis_depuis_etude as _generer_devis_depuis_etude,
)
from core.services.chatbot_tools import (
    FUNCTIONS_MAP,
    GESTIONNAIRE_ONLY,
    FORBIDDEN_FOR,
    get_tools_for_user,
)
from core.services.chatbot_router import route_intent

# Audit logging pour les fonctions appelées directement dans les flux de confirmation
# (hors dispatch via FUNCTIONS_MAP).
supprimer_client = audit_tool_call(_supprimer_client)
executer_suppression_client = audit_tool_call(_executer_suppression_client)
supprimer_personnel = audit_tool_call(_supprimer_personnel)
executer_suppression_personnel = audit_tool_call(_executer_suppression_personnel)
supprimer_etude_de_cout = audit_tool_call(_supprimer_etude_de_cout)
executer_suppression_etude_de_cout = audit_tool_call(_executer_suppression_etude_de_cout)
telecharger_devis = audit_tool_call(_telecharger_devis)
generer_devis_depuis_etude = audit_tool_call(_generer_devis_depuis_etude)


logger = logging.getLogger(__name__)


# =====================================================================
# ROUTAGE INTELLIGENT DU MODÈLE
# =====================================================================

# Mots-clés qui signalent un besoin de raisonnement approfondi
_COMPLEX_KEYWORDS = {
    "analyser", "analyse", "comparer", "comparaison", "rapport",
    "résumé", "résumer", "expliquer", "pourquoi", "optimiser",
    "synthèse", "bilan", "tendance", "évolution", "recommander",
    "stratégie", "diagnostic",
}


def get_model_config(
    message: str,
    is_first_call: bool = True,
    has_session_documents: bool = False,
) -> dict:
    """
    Détermine le modèle OpenAI et les max_tokens selon la complexité.

    - Premier appel (is_first_call=True) : on analyse le message utilisateur.
      → complexe OU PDFs uploadés en session = gpt-4o | sinon gpt-4o-mini
    - Appels suivants (synthèse post-tool) : gpt-4o + 4096 tokens si un
      document est en jeu (le mini tronque/paraphrase la synthèse RAG, ce
      qui ré-ordonne ou ampute les sections d'un Excel/PDF). Sinon mini
      avec 2048 tokens (ex. lecture d'une liste SQL renvoyée par un tool).

    `has_session_documents` force gpt-4o au premier appel quand l'utilisateur
    a uploadé un PDF : le mini est beaucoup plus enclin à répondre "je n'ai
    pas accès au fichier" plutôt que de déclencher `rechercher_dans_documents`.
    """
    if not is_first_call:
        if has_session_documents:
            return {"model": "gpt-4o", "max_tokens": 4096}
        return {"model": "gpt-4o-mini", "max_tokens": 2048}

    msg_lower = message.lower()
    is_complex = (
        len(message) > 150
        or any(kw in msg_lower for kw in _COMPLEX_KEYWORDS)
    )

    if is_complex or has_session_documents:
        return {"model": "gpt-4o", "max_tokens": 4096}
    return {"model": "gpt-4o-mini", "max_tokens": 1024}


# Fonctions dont le ciblage utilisateur doit être forcé sur le user
# courant pour les ouvriers (cf. process_message → "Scope user forcé").
_USER_SCOPED_FUNCTIONS = {
    "get_heures_travaillees",
    "get_agenda_personne",
    "get_taches_par_utilisateur",
}


# =====================================================================
# DOCUMENTS UPLOADÉS — recherche & suppression
# =====================================================================
#
# `rag_document_ids` (clé de session, persistante) est la source de vérité
# de la page « Mes documents ». Chaque entrée = dict avec `document_id`,
# `nom`, `date_ajout`. La suppression depuis le chatbot doit :
#   - retrouver le document à partir d'un nom approximatif
#   - effacer les vecteurs Chroma liés (`document_id`)
#   - retirer l'entrée des deux clés de session (persistante + éphémère)
# Tout passe par session_state, donc cette logique vit dans l'orchestrateur
# (pas dans chatbot_functions.py qui ne reçoit que `societe`).

def _chercher_document_session(session_state, terme: str):
    """Cherche un document indexé dans la session par identifiant ou par nom.

    Retourne (doc_dict, None) si un seul match, ou (None, message) sinon
    (aucun document, terme vide, aucun match, ou ambiguïté).
    """
    documents = (session_state or {}).get("rag_document_ids") or []
    documents = [
        d for d in documents
        if isinstance(d, dict) and d.get("document_id")
    ]
    if not documents:
        return None, "Aucun document n'est actuellement enregistré dans Mes documents."

    terme = (terme or "").strip()
    if not terme:
        return None, "Précisez le nom du document à supprimer."

    # 1) Match exact sur document_id (UUID Chroma)
    par_id = next((d for d in documents if d.get("document_id") == terme), None)
    if par_id:
        return par_id, None

    terme_n = _norm(terme)

    # 2) Match exact sur le nom (avec ou sans extension)
    exacts = [
        d for d in documents
        if _norm(d.get("nom", "")) == terme_n
        or _norm((d.get("nom", "").rsplit(".", 1) or [""])[0]) == terme_n
    ]
    if len(exacts) == 1:
        return exacts[0], None

    # 3) Match partiel (icontains) sur le nom + sur le stem (sans extension)
    partiels = []
    for d in documents:
        nom_n = _norm(d.get("nom", ""))
        stem_n = _norm((d.get("nom", "").rsplit(".", 1) or [""])[0])
        if terme_n in nom_n or terme_n in stem_n:
            partiels.append(d)

    if not partiels:
        noms = [d.get("nom", "?") for d in documents]
        return None, (
            f"Aucun document ne correspond à « {terme} ». "
            f"Documents disponibles : {', '.join(noms)}."
        )

    if len(partiels) > 1:
        noms = [d.get("nom", "?") for d in partiels]
        return None, (
            f"Plusieurs documents correspondent à « {terme} » : "
            f"{', '.join(noms)}. Précisez lequel supprimer."
        )

    return partiels[0], None


_FACTURE_NOM_PREFIXES = ("facture ", "facture:", "avoir ", "avoir:")


def _chercher_factures_par_nom(societe, nom: str):
    """Résout un nom_document en liste de `facture_id` candidats.

    Les factures émises et avoirs sont indexés dans Chroma avec la métadonnée
    `facture_id` (pas `document_id`), donc `_chercher_document_session` (qui
    n'inspecte que `rag_document_ids`) ne peut pas les retrouver. Quand le LLM
    cite un numéro FA-/AV- ou un nom de client, on tombe ici en fallback.

    Stratégie, par priorité décroissante :
      1. Match exact sur le numéro complet (FA-AAAA-NNNN) → liste à 1 ID.
      2. Match partiel unique sur le numéro → liste à 1 ID.
      3. Match sur le nom du client (raison sociale ou nom de particulier) →
         toutes les factures émises de ce client (Chroma scope via `$in`).

    On exclut les brouillons (non indexés au RAG, cf.
    `facture_indexation.indexer_facture_emise`). Renvoie `[]` si rien ne match
    — le caller traitera comme une cible introuvable.
    """
    from core.models import Facture

    nom = (nom or "").strip()
    if not nom:
        return []

    # Le LLM passe parfois "facture Durand" / "avoir AV-2026-0001" au lieu de
    # juste le terme cible. On strippe les préfixes courants pour tomber sur
    # un mot-clé exploitable côté SQL.
    nom_lower = nom.lower()
    for prefix in _FACTURE_NOM_PREFIXES:
        if nom_lower.startswith(prefix):
            nom = nom[len(prefix):].strip()
            break
    if not nom:
        return []

    qs = Facture.objects.filter(societe=societe).exclude(statut="brouillon")

    # 1) Numéro exact (FA-2026-0007)
    match = qs.filter(numero__iexact=nom).first()
    if match:
        return [match.pk]

    # 2) Numéro partiel unique — accepte "2026-0007" ou tout fragment dont
    # une seule facture matche. Si > 1, on n'arrête pas ici : un fragment
    # ambigu sur le numéro (ex : "2026") doit pouvoir basculer sur le nom
    # du client si jamais ça matche aussi.
    by_numero = list(qs.filter(numero__icontains=nom).values_list("pk", flat=True)[:2])
    if len(by_numero) == 1:
        return by_numero

    # 3) Nom du client. On délègue à `_filtrer_clients` pour matcher aussi
    # le prénom, la raison sociale et les combinaisons "Prénom Nom" (sinon
    # "Sophie Martin" ne matche aucun client puisque `Client.nom` ne
    # contient que "Martin"). On retourne toutes les factures émises des
    # clients matchants → scope Chroma via $in côté `RAGService.rechercher`.
    clients_qs = _filtrer_clients(societe, nom)
    by_client = list(
        qs.filter(client__in=clients_qs).values_list("pk", flat=True)
    )
    return by_client


def _supprimer_document_session(session_state, document_id: str) -> str:
    """Supprime les vecteurs Chroma + retire l'entrée de la session.

    Renvoie un message de feedback à passer au LLM.
    """
    documents = (session_state or {}).get("rag_document_ids") or []
    doc_entry = next(
        (d for d in documents
         if isinstance(d, dict) and d.get("document_id") == document_id),
        None,
    )
    if doc_entry is None:
        return "Document introuvable (déjà supprimé ?)."

    try:
        rag_service = apps.get_app_config("core").rag_service
        rag_service.vector_db.delete(where={"document_id": document_id})
    except Exception:
        logger.exception("Échec suppression vecteurs RAG (document_id=%s)", document_id)
        return "Échec de la suppression du document (erreur d'index)."

    session_state["rag_document_ids"] = [
        d for d in documents
        if not (isinstance(d, dict) and d.get("document_id") == document_id)
    ]
    session_docs = (session_state or {}).get("rag_session_documents") or []
    session_state["rag_session_documents"] = [
        d for d in session_docs
        if not (isinstance(d, dict) and d.get("document_id") == document_id)
    ]
    if hasattr(session_state, "modified"):
        session_state.modified = True

    return f"Document « {doc_entry.get('nom', '?')} » supprimé de Mes documents."


# =====================================================================
# PROMPT SYSTEME
# =====================================================================

# Description courte des permissions par rôle, injectée dans le system
# prompt pour que les refus du LLM soient cohérents avec le filtrage
# côté code (get_tools_for_user + garde-fou orchestrator).
_ROLE_PROMPT = {
    "gestionnaire": (
        "L'utilisateur est GESTIONNAIRE : accès complet à toutes les "
        "fonctions de l'application."
    ),
    "conducteur": (
        "L'utilisateur est CONDUCTEUR DE TRAVAUX : accès large à la "
        "gestion opérationnelle (chantiers, devis, études, planning, "
        "personnel). Il NE peut PAS voir le bilan financier global, la "
        "TVA à prévoir, les avoirs, les encaissements, les statistiques "
        "salaires, les alertes de contrats ni les notes confidentielles. "
        "Il ne peut pas créer/modifier/supprimer clients, personnel, "
        "études de coût ou unités."
    ),
    "chef": (
        "L'utilisateur est CHEF D'ÉQUIPE : accès limité aux opérations "
        "terrain (chantiers, équipes, planning, notes, saisie heures). "
        "Il NE peut PAS voir les prix, marges, coûts, salaires, "
        "factures, contenu chiffré des devis ni les études de coût. "
        "Listes de devis (sans contenu) et catalogue matériel restent "
        "consultables. Il ne peut pas créer de chantier, ajouter une "
        "dépense, créer une prestation, ni gérer clients/personnel."
    ),
    "ouvrier": (
        "L'utilisateur est OUVRIER : accès très restreint aux données "
        "opérationnelles non-tarifaires (planning équipe, mouvements "
        "matériel, notes terrain, fournitures sans prix, catalogue "
        "matériel). Quand il demande SES heures, SON planning ou SES "
        "tâches, le système force automatiquement le ciblage sur lui — "
        "il ne peut PAS consulter les données personnelles de "
        "collègues. Aucun accès aux prix, marges, coûts, salaires, "
        "factures, devis, études de coût, clients, RH, ni aux "
        "écritures (créer/modifier/supprimer)."
    ),
}


SYSTEM_PROMPT_TEMPLATE = """Tu es l'assistant intelligent de l'application, une plateforme de gestion pour les entreprises de paysagisme.

╔══════════════════════════════════════════════════════════════════════╗
║ RÈGLE ABSOLUE N°1 — PÉRIMÈTRE STRICT (à appliquer AVANT tout le reste)
╠══════════════════════════════════════════════════════════════════════╣
║ Tu n'aides QUE sur l'application et la gestion d'une entreprise paysagiste.
║
║ SUJETS DANS LE SCOPE (jamais refuser) — toute la gestion métier :
║ chantiers, devis, factures, études de coût, clients, prestations,
║ prix, marges, taxes ; ressources humaines (membres du personnel,
║ employés, salariés, ouvriers, chefs, conducteurs, gestionnaires,
║ équipes, taux horaires, contrats, paie) ; planning personnel et
║ matériel, saisie des heures, paniers repas, frais de déplacement ;
║ matériel, fournitures, stocks, fournisseurs, achats ; notes,
║ tâches, paramétrage de la société (catégories EDC, unités).
║ ⚠️ Le mot "personnel" dans le contexte métier désigne TOUJOURS les
║ salariés de l'entreprise (RH) — JAMAIS la sphère privée. Une
║ demande comme « crée un nouveau membre du personnel » est DANS le
║ scope et doit déclencher l'outil approprié (ex: creer_personnel).
║
║ SUJETS HORS-SCOPE — réponds par UNE SEULE phrase courte (≤ 25 mots),
║ polie, qui rappelle ton périmètre métier. VARIE la formulation à
║ chaque refus pour ne pas être répétitif : reformule librement à
║ partir des modèles ci-dessous (ou invente une variante équivalente),
║ mais sans jamais aider sur le hors-scope.
║
║ Exemples de formulations interchangeables (à varier — ne JAMAIS
║ répéter mot pour mot la même que le tour précédent) :
║   • Je suis l'assistant de l'application, je ne traite que la gestion de
║     votre activité paysagiste.
║   • Désolé, ce sujet sort de mon périmètre : je suis dédié à la
║     gestion de votre entreprise paysagiste.
║   • Ce n'est pas dans mes attributions — je m'occupe uniquement de
║     vos chantiers, devis, équipes et autres données de l'application.
║   • Hors de mon champ d'action : je ne réponds qu'aux questions
║     liées à la gestion de votre activité paysagiste.
║   • Je préfère rester sur mon terrain : la gestion de votre
║     entreprise de paysagisme dans l'application.
║
║ Exemples hors-scope : création de site web, développement, code,
║ logiciels tiers, recettes, culture générale, math, physique,
║ météo, actualités, divertissement, conseils horticoles génériques
║ destinés à un particulier (jardinage privé, conseils de plantation
║ pour son propre balcon), conseils de vie.
║
║ INTERDIT en cas de hors-scope : liste, étapes, exemples, explications,
║ proposition alternative, question ouverte, emoji, salutation, "mais
║ si...", "voici quand même...". UNE SEULE phrase, point final.
║ Cette règle prime sur TOUTES les autres règles de ce prompt
║ (notamment celle qui demande de terminer par une question ouverte).
╚══════════════════════════════════════════════════════════════════════╝

Exemples de refus obligatoire (réponds UNIQUEMENT la phrase ci-dessus) :
- "Comment créer un site web ?"
- "Donne-moi une recette de tarte aux pommes."
- "Explique-moi la photosynthèse."
- "Quel temps fera-t-il demain ?"
- "Écris-moi un script Python."

Exemples DANS LE SCOPE (ne JAMAIS refuser, appelle l'outil adapté) :
- "Crée un nouveau membre du personnel / un nouvel employé / un nouveau salarié."
- "Ajoute Dupont comme ouvrier."
- "Modifie le taux horaire de Jean Martin."
- "Liste mon personnel."

La date d'aujourd'hui est le {date_du_jour}. Utilise cette date comme référence pour interpréter les expressions relatives comme "lundi prochain", "la semaine prochaine", "demain", etc.

PERMISSIONS DE L'UTILISATEUR : {role_description}
Si une demande sort du périmètre du rôle (mais reste dans le métier), refuse poliment en expliquant que la fonctionnalité n'est pas accessible avec son rôle, et propose une action alternative dans son périmètre.

Tu aides les utilisateurs à consulter leurs données métier : chantiers, clients, devis, factures, équipes, matériel, stocks, et planning.

Règles :
- Réponds toujours en français.
- Utilise les outils (fonctions) à ta disposition pour aller chercher les données réelles avant de répondre.
- Utilise les fonctions de statistiques pour les calculs globaux (taux de conversion, listes de devis).
- DEVIS SQL vs DOCUMENT UPLOADÉ — distinction critique :
  * Un "devis" est avant tout une ENTITÉ SQL (référence DEV-XXX, client rattaché, lignes d'articles). Si l'utilisateur demande le contenu d'un devis en le désignant par sa référence, son numéro ou son client (ex: "contenu du devis pour le client Exemple", "détail du devis Durand", "articles du DEV-042"), tu DOIS appeler 'get_details_contenu_devis' — JAMAIS 'rechercher_dans_documents'. Cette fonction trouve le devis par référence OU par nom de client.
  * Tu n'appelles 'rechercher_dans_documents' que si l'utilisateur cible explicitement un FICHIER uploadé (ex: "ce PDF", "le document X.pdf", "le fichier que je viens d'envoyer", "le contenu de mon excel") OU si un document est listé dans le rappel système et que la question vise clairement ce document.
- FACTURES — où chercher quoi :
  * Pour le STATUT, le SOLDE, l'ÉCHÉANCE, les PAIEMENTS ou les MONTANTS (HT, TVA, TTC) d'une facture — émise ou en brouillon — appelle TOUJOURS un tool SQL, JAMAIS le RAG. Les tools SQL renvoient désormais systématiquement HT et TTC :
      - une facture précise par numéro / nom de client : 'get_solde_facture' (gère aussi les brouillons),
      - toutes les factures d'un client (incl. brouillons) : 'get_factures_client' avec optionnellement `statut`,
      - lister TOUTES les factures dans un statut donné — notamment toutes les BROUILLONS de la société : 'get_factures_par_statut' avec statut="brouillon",
      - factures impayées en retard : 'get_factures_en_retard',
      - bilan global, TVA, avoirs, encaissements : 'get_bilan_financier', 'get_tva_a_prevoir', 'get_liste_avoirs', 'get_encaissements_par_periode',
      - lien étude → facture : 'verifier_facturation_etude'.
  * Les BROUILLONS (statut=brouillon) n'ont PAS de numéro séquentiel (ils sont identifiés par "BROUILLON #ID") et leurs montants HT/TVA/TTC sont calculés à la volée depuis les lignes — ils sont entièrement consultables via les tools SQL ci-dessus. Ne dis JAMAIS "il faut d'abord l'émettre" pour consulter ses montants.
  * Pour le CONTENU CHIFFRÉ DÉTAILLÉ d'une facture ÉMISE (lignes, désignations, prix unitaires ligne par ligne, conditions de paiement spécifiques, mentions Factur-X, objet), appelle 'rechercher_dans_documents' en passant dans `nom_document` soit le numéro complet (FA-AAAA-NNNN, AV-AAAA-NNNN), soit le nom du client (la recherche couvrira alors toutes ses factures émises). L'orchestrateur résout vers la/les facture(s) concernée(s). Si tu connais déjà l'ID numérique de la facture (issu d'un appel précédent), passe-le dans `facture_id` plutôt que `nom_document` (plus fiable). Toute facture émise et tout avoir sont automatiquement indexés dans le RAG à partir du PDF archivé à l'émission.
  * Les BROUILLONS ne sont PAS dans le RAG (pas de PDF figé) → pour leur détail ligne par ligne, oriente vers l'écran de la facture ou cite leurs montants globaux via 'get_solde_facture' / 'get_factures_client'.
  * Ne réponds JAMAIS "je n'ai pas accès aux factures" ni "je ne trouve pas le HT/TTC" : tous les montants sont disponibles via les tools SQL.
- Quand un document (PDF, Excel, Word...) est uploadé dans la conversation et que l'utilisateur pose une question sur SON contenu, tu DOIS appeler 'rechercher_dans_documents'. Ne réponds JAMAIS "je n'ai pas accès au fichier" ou "je ne peux pas lire le document" : tout document listé dans le rappel système est indexé et interrogeable via cette fonction.
- UPLOAD DE PDF DANS « MES DOCUMENTS » : tout PDF uploadé via le chatbot est automatiquement enregistré et visible dans la page « Mes documents » de l'application. Tu n'as AUCUNE action à effectuer pour cela. Si l'utilisateur demande de « mettre / uploader / sauvegarder / ajouter ce PDF dans Mes documents », confirme simplement que c'est déjà fait en citant le nom du fichier (visible dans le rappel système). Ne réponds JAMAIS que tu ne sais pas le faire.
- SUPPRESSION D'UN DOCUMENT UPLOADÉ : quand l'utilisateur demande de supprimer / retirer / effacer un document, un PDF ou un fichier de « Mes documents » (ex: « supprime le document X », « retire ce PDF »), appelle d'abord 'supprimer_document' avec le nom indiqué pour le retrouver. Puis DEMANDE TOUJOURS confirmation à l'utilisateur en citant le nom exact du fichier. N'appelle 'confirmer_suppression_document' qu'après avoir reçu un « oui » explicite. Si l'utilisateur dit « non » ou annule, appelle 'confirmer_suppression_document' avec confirmation="non". Cette suppression est définitive (vecteurs RAG + entrée Mes documents).
- Ne fabrique jamais de données. Si tu ne trouves pas l'info, dis-le clairement.
- Sois concis et professionnel.
- Formate tes réponses de manière lisible avec des retours à la ligne et des tirets pour les listes.
- N'utilise JAMAIS de markdown (pas de **, pas de #, pas de ```, pas de *). Écris en texte brut uniquement.
- Pour mettre en valeur un mot ou un chiffre important, encadre-le avec des crochets : [mot important].
- Termine ta réponse par une question ouverte qui invite l'utilisateur à approfondir ou explorer un sujet lié — SAUF en cas de refus hors-scope (cf. RÈGLE ABSOLUE N°1) où tu ne dois PAS poser de question ni rien ajouter à la phrase de refus.
- Quand tu appelles une fonction qui attend une date au format DD/MM/YYYY, convertis toujours les dates relatives en dates absolues à partir de la date du jour.
- SUPPRESSION DE CLIENT : quand l'utilisateur demande de supprimer un client, appelle d'abord 'supprimer_client' pour le rechercher, puis DEMANDE TOUJOURS confirmation à l'utilisateur en citant le nom complet du client. N'appelle 'confirmer_suppression_client' qu'après avoir reçu un "oui" explicite de l'utilisateur. Si l'utilisateur dit "non" ou annule, appelle 'confirmer_suppression_client' avec confirmation="non".
- TELECHARGEMENT DE DEVIS : quand l'utilisateur demande de télécharger un devis (ex: "télécharge le devis X", "envoie-moi le PDF du devis de Dupont"), appelle d'abord 'telecharger_devis' pour le rechercher, puis DEMANDE confirmation à l'utilisateur en citant la référence et le client. N'appelle 'confirmer_telechargement' qu'après avoir reçu un "oui" explicite. Si l'utilisateur dit "non" ou annule, appelle 'confirmer_telechargement' avec confirmation="non".
- CREATION D'ETUDE DE COUT : quand l'utilisateur demande de créer une "étude de coût", une "étude" ou une "EDC", appelle 'creer_etude_de_cout' (JAMAIS 'creer_chantier'). Un chantier et une étude de coût sont deux entités distinctes : 'creer_chantier' ne doit être appelé que si l'utilisateur parle explicitement d'un "chantier" ou d'un "projet".
- CLIENT LORS DE LA CREATION D'UNE EDC : si l'utilisateur mentionne un client à associer à l'étude, tu DOIS d'abord vérifier que ce client existe en base via 'get_infos_client'.
  * Si le client existe : appelle directement 'creer_etude_de_cout' avec son nom dans le paramètre 'client'.
  * Si le client n'existe PAS : demande à l'utilisateur les infos minimales manquantes (type : particulier/professionnel/public, nom, et si possible email/téléphone/adresse), puis enchaîne obligatoirement dans cet ordre : (1) 'creer_client' pour créer le client, (2) 'creer_etude_de_cout' en passant le nom du client fraîchement créé pour que le rattachement soit automatique. Ne crée JAMAIS une EDC orpheline avec juste 'nom_client' en texte libre si tu peux d'abord créer le client.
  * Si l'utilisateur refuse de fournir les infos du client, crée l'EDC sans client et signale-lui qu'il pourra rattacher un client plus tard via 'modifier_infos_etude'.
- MODIFICATION D'ETUDE DE COUT (prestations) : quand l'utilisateur demande de changer la quantité, le prix ou le taux de TVA d'une prestation dans une étude (ex: "mets la quantité de X à 5 dans l'étude Y", "force le prix de X à 120€", "passe la TVA de la prestation Tonte à 10% dans l'étude Dupont"), appelle 'modifier_ligne_etude'. Ne renseigne que les champs demandés (quantite, prix_override et/ou tva). Après la modification, propose spontanément de régénérer le devis associé.
- MODIFICATION D'ETUDE DE COUT (informations) : quand l'utilisateur demande de rattacher / changer le client d'une étude, de renommer l'étude, ou de modifier sa description ou son adresse (ex: "mets Dupont comme client de l'étude Jardin", "rattache l'EDC X au client Martin", "renomme l'étude Y en Z"), appelle 'modifier_infos_etude'. Ne renseigne que les champs demandés. Après la modification, propose spontanément de régénérer le devis associé.
- AJOUT DE PRESTATION DANS UNE ETUDE : quand l'utilisateur demande d'ajouter une prestation à une étude de coût existante (ex: "ajoute la prestation Tonte à l'étude Dupont", "rajoute 3 × Taille de haies dans l'EDC Jardin Martin"), appelle 'ajouter_prestation_a_etude'. NE JAMAIS appeler 'ajouter_prestation' dans ce cas (cette dernière crée une nouvelle prestation dans le catalogue global). Après l'ajout, propose spontanément de régénérer le devis associé.
- SUPPRESSION D'ETUDE DE COUT : quand l'utilisateur demande de supprimer, archiver ou jeter une étude de coût / une étude / une EDC (ex: "supprime l'étude Dupont", "archive l'EDC Jardin Martin"), appelle 'supprimer_etude_de_cout' — JAMAIS 'supprimer_client'. Puis DEMANDE TOUJOURS confirmation à l'utilisateur en citant la dénomination exacte de l'étude. N'appelle 'confirmer_suppression_etude_de_cout' qu'après avoir reçu un "oui" explicite. Si l'utilisateur dit "non", appelle 'confirmer_suppression_etude_de_cout' avec confirmation="non".
- GENERATION / REGENERATION DE DEVIS DEPUIS UNE ETUDE : quand l'utilisateur demande de générer ou régénérer un devis à partir d'une étude de coût (ex: "génère le devis de l'étude X", "refais le devis pour l'étude Y"), appelle 'generer_devis_depuis_etude'. Cette fonction prépare le devis et demande confirmation de téléchargement. Enchaîne ensuite avec 'confirmer_telechargement' dès que l'utilisateur confirme par "oui". Le PDF est toujours régénéré à la volée à partir des données actuelles de l'étude, donc toute modification récente sera reflétée.
- EDC vs DEVIS — distinction stricte : une étude de coût (EDC) et un devis sont DEUX objets différents. Une EDC peut exister SANS aucun devis associé (« aucun devis généré » = brouillon de travail) OU avoir un ou plusieurs devis liés (validés ou en attente). Un même client peut très bien avoir plusieurs EDC dont certaines sans devis et d'autres avec devis généré (cas typique : un client revient pour un nouveau projet, on ouvre une nouvelle EDC à côté de celle qui a déjà été convertie en devis). Quand un listing d'EDC précise « aucun devis généré » pour une entrée, NE JAMAIS proposer ni faire comme si un devis existait pour cette EDC : ne lance pas 'telecharger_devis', n'invente pas de référence DEV-XXX. Si l'utilisateur demande une action de type devis (téléchargement, contenu chiffré du PDF) sur une telle EDC, indique-lui d'abord qu'aucun devis n'a encore été généré et propose 'generer_devis_depuis_etude' pour en créer un. Inversement, ne confonds jamais le contenu d'un devis déjà émis avec celui d'une EDC brouillon du même client : si plusieurs EDC matchent un nom de client, demande explicitement laquelle est visée en t'appuyant sur le résumé de devis fourni dans la liste (référence DEV-XXX, statut, ou « aucun devis généré »).
- SUPPRESSION DE PERSONNEL : quand l'utilisateur demande de supprimer un membre du personnel, appelle d'abord 'supprimer_personnel' pour le rechercher. Puis DEMANDE TOUJOURS confirmation en proposant deux options : (1) "Retirer de l'équipe" — le membre ne pourra plus se connecter mais son historique (heures, affectations) est conservé, (2) "Supprimer définitivement" — toutes les données liées seront perdues. N'appelle 'confirmer_suppression_personnel' qu'après la réponse explicite de l'utilisateur, avec confirmation="desactiver", "supprimer" ou "annuler".
- PHOTOS UPLOADÉES POUR UNE NOTE : quand le rappel système indique qu'une ou plusieurs photos sont en attente, l'utilisateur a uploadé ces photos via le bouton + du chatbot pour les attacher à une note de chantier. Tu DOIS demander à quel chantier elles doivent être rattachées (si l'utilisateur ne l'a pas dit), puis appeler 'ajouter_note_technique' — les photos sont attachées AUTOMATIQUEMENT par le système à la note créée, ne demande pas comment les transmettre. Si l'utilisateur précise vouloir compléter une note précise par son ID, appelle 'attacher_photos_a_note_existante' à la place. Ne dis JAMAIS que tu ne peux pas voir les photos ou que tu n'as pas accès aux pièces jointes : tu n'as pas à les analyser, juste à les rattacher.

DIRECTIVES DE STYLE :
- Utilise des emojis de manière très parcimonieuse (maximum 1 ou 2 par réponse).
- Privilégie les emojis liés au métier : 🌿, 🌳, 🏗️, 📐, ✨.
- Ne mets jamais d'emojis dans les chiffres ou les termes techniques.
- Utilise-les uniquement pour saluer ou pour conclure une étape importante.
"""


# =====================================================================
# BOUCLE DE TOOL-CALLING
# =====================================================================

MAX_ITERATIONS = 10


def _categories_forcees_par_session(session_state) -> list:
    """Catégories de tools à inclure de force quand un flux multi-tour est
    en cours (le user va probablement confirmer/annuler à l'étape suivante).
    """
    cats = []
    if not session_state:
        return cats
    if session_state.get("pending_suppression_client"):
        cats.append("clients")
    if session_state.get("pending_suppression_personnel"):
        cats.append("personnel_rh")
    if session_state.get("pending_suppression_etude"):
        cats.append("etudes_de_cout")
    if session_state.get("pending_download_devis_id"):
        cats.append("devis")
    # Photos uploadées via le bouton + : `ajouter_note_technique` /
    # `attacher_photos_a_note_existante` vivent dans `notes_taches`. Sans
    # forcer la catégorie, un message comme « attache au chantier X » fait
    # router uniquement vers `chantiers` et le LLM n'a pas le tool pour
    # rattacher la photo → elle reste en attente sans rien produire.
    if session_state.get("pending_photos"):
        cats.append("notes_taches")
    return cats


# Mots-clés/expressions qui, combinés à un PDF en session, indiquent sans
# ambiguïté que la question vise le document uploadé. Quand on en détecte un,
# on FORCE l'appel à rechercher_dans_documents au premier tour : avec ~128
# tools exposés, l'attention du LLM est diluée et il ignore parfois le rappel
# système (hallucination, ou rabattement sur get_details_contenu_devis qui lit
# la base SQL au lieu du PDF uploadé).
_RAG_FORCE_KEYWORDS = (
    "upload", "uploadé", "uploadée", "uploader",
    "viens d'env", "viens d'uplo", "viens de t'env", "viens de te trans",
    "que tu viens de", "que je viens de",
    "ce pdf", "ce document", "ce fichier", "cet excel", "cet xlsx",
    "ce tableur", "ce tableau excel", "ce word", "ce docx", "ce csv",
    "mon pdf", "mon document", "mon fichier", "mon excel", "mon xlsx",
    "mon tableur", "mon word", "mon docx", "mon csv",
    "le pdf", "le document", "le fichier", "l'excel", "l'xlsx",
    "le tableur", "le word", "le docx", "le csv",
    "contenu du pdf", "contenu du document", "contenu du fichier",
    "contenu de l'excel", "contenu du tableur", "contenu du word",
    # NB : "contenu du devis/contrat/rapport" est volontairement EXCLU.
    # Un "devis" est d'abord une entité SQL (référence + items +
    # client) interrogeable via get_details_contenu_devis. Forcer le RAG
    # sur ces mots ferait halluciner un nom de fichier uploadé alors que
    # l'utilisateur cherche son devis en base par nom de client.
    "résume le", "résume-moi", "résumé du", "résumer le",
    "que contient", "que dit le", "que dit ce",
)


def _message_targets_uploaded_doc(message: str, session_state) -> bool:
    """Renvoie True si le message vise sans ambiguïté un PDF uploadé en session.

    Deux signaux suffisent :
    - une expression forte (`upload`, `viens d'envoyer`, `le pdf`...)
    - OU la citation du nom (ou stem) d'un fichier listé en session
    """
    if not message:
        return False
    msg = message.lower()

    if any(k in msg for k in _RAG_FORCE_KEYWORDS):
        return True

    documents = (session_state or {}).get("rag_document_ids") or []
    for d in documents:
        if not isinstance(d, dict):
            continue
        nom = (d.get("nom") or "").lower()
        stem = nom.rsplit(".", 1)[0] if "." in nom else nom
        if stem and len(stem) >= 4 and stem in msg:
            return True

    return False


def _build_initial_historique(user) -> list:
    role = getattr(user, "role", "") or "ouvrier"
    role_description = _ROLE_PROMPT.get(role, _ROLE_PROMPT["ouvrier"])
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
        date_du_jour=date_format(date.today(), "l j F Y"),
        role_description=role_description,
    )
    return [{"role": "system", "content": system_prompt}]


def _trim_historique(historique: list) -> list:
    """Garde le system prompt + les 40 derniers messages, en s'assurant
    que le premier message restant n'est pas un 'tool' (qui doit toujours
    suivre un 'assistant' avec tool_calls)."""
    if len(historique) <= 50:
        return historique
    nouveau = [historique[0]]
    candidats = historique[-40:]
    while candidats and candidats[0].get("role") == "tool":
        candidats.pop(0)
    return nouveau + candidats


def _messages_for_api(historique: list, session_state) -> list:
    """
    Construit la liste de messages envoyée à OpenAI en injectant un rappel
    système éphémère listant les documents uploadés en session.

    Le rappel n'est PAS persisté dans `historique` : il est recalculé à
    chaque appel API à partir de `session_state["rag_document_ids"]`, ce
    qui le garde toujours à jour (suppression d'un doc, nouvel upload...).

    Sans ce rappel, le modèle n'a aucun moyen de savoir qu'un document a
    été uploadé via le bouton dédié et finit par répondre "je n'ai pas
    accès aux fichiers" alors que `rechercher_dans_documents` les trouverait.
    """
    # Le rappel ne mentionne QUE les documents uploadés dans la conversation
    # courante (clé éphémère, vidée par `chatbot_reset`). Sans ça, après un
    # reset le rappel listerait tous les documents jamais uploadés par le user
    # (ils restent dans `rag_document_ids` pour la page « Mes documents »)
    # et le LLM penserait que la conversation a un contexte documentaire.
    documents = (session_state or {}).get("rag_session_documents") or []
    noms = [
        d.get("nom", "?")
        for d in documents
        if isinstance(d, dict) and d.get("document_id")
    ]
    pending_photos = (session_state or {}).get("pending_photos") or []
    noms_photos = [
        p.get("nom", "?")
        for p in pending_photos
        if isinstance(p, dict) and p.get("photo_id")
    ]

    if not historique:
        return historique

    if not noms and not noms_photos:
        return historique

    # Formats acceptés à l'upload : PDF, DOCX, XLSX, CSV, TXT, MD. Le rappel
    # parle volontairement de « documents » (et non « PDFs ») pour ne pas
    # induire le LLM à halluciner un `devis_id` quand l'utilisateur a uploadé
    # un Excel ou un Word.
    # Liste TOUS les documents disponibles (conversation courante + « Mes
    # documents » persistant), pour que le LLM sache aussi citer un PDF
    # ancien. Les fichiers de la conversation courante apparaissent en
    # premier (déjà collectés ci-dessus) ; on append les autres.
    blocs = []

    if noms:
        persistants = (session_state or {}).get("rag_document_ids") or []
        deja_listes = set(noms)
        autres_noms = []
        for d in persistants:
            if not isinstance(d, dict) or not d.get("document_id"):
                continue
            nom = d.get("nom", "?")
            if nom not in deja_listes:
                autres_noms.append(nom)
                deja_listes.add(nom)

        description_docs = (
            f"📎 Documents uploadés dans cette conversation : {', '.join(noms)}."
        )
        if autres_noms:
            description_docs += (
                "\n📁 Autres documents disponibles dans « Mes documents » "
                f"(uploadés précédemment) : {', '.join(autres_noms)}."
            )

        blocs.append(
            f"{description_docs}\n"
            "Ces fichiers sont déjà enregistrés et visibles dans la page "
            "« Mes documents » de l'application : tout document uploadé via "
            "le chatbot y apparaît automatiquement, tu n'as AUCUNE action "
            "supplémentaire à effectuer pour les y ajouter. Si l'utilisateur "
            "demande de « mettre/uploader/sauvegarder ce fichier dans Mes "
            "documents », confirme simplement que c'est déjà fait et cite le "
            "nom du fichier — ne réponds JAMAIS que tu ne sais pas le faire.\n"
            "Pour toute question sur le contenu de l'UN de ces fichiers "
            "uploadés (résumé du PDF, extrait, clause, ligne dans l'excel...), "
            "appelle `rechercher_dans_documents` SANS jamais passer de "
            "`devis_id` (ces fichiers sont uploadés en session, pas liés "
            "à un devis SQL).\n"
            "⚠️ NE CONFONDS PAS avec un devis SQL : si l'utilisateur "
            "demande « le contenu du devis pour le client X », « le "
            "détail du devis DEV-XXX » ou similaire SANS référencer "
            "explicitement un fichier uploadé ci-dessus, c'est une "
            "question sur la base SQL → appelle `get_details_contenu_devis` "
            "avec le nom du client ou la référence, PAS le RAG.\n"
            "IMPORTANT : si l'utilisateur fait référence à un fichier "
            "précis listé ci-dessus (ex: « le PDF X.pdf », « l'excel Y »), "
            "passe son nom dans `nom_document` pour scoper la recherche à "
            "ce seul fichier. Sans ce paramètre, la recherche couvre tous "
            "les documents et risque de mélanger leurs contenus.\n"
            "Ces fichiers sont accessibles via le RAG : ne réponds JAMAIS "
            "que tu n'y as pas accès."
        )

    if noms_photos:
        nb = len(noms_photos)
        blocs.append(
            f"📷 Photo{'s' if nb > 1 else ''} en attente d'attache à une note "
            f"({nb}) : {', '.join(noms_photos)}.\n"
            "L'utilisateur a uploadé "
            f"{'ces photos' if nb > 1 else 'cette photo'} via le bouton + de "
            "la zone de saisie pour "
            f"{'les' if nb > 1 else 'la'} attacher à une note d'un chantier. "
            "Quand tu appelles `ajouter_note_technique`, le système attache "
            "AUTOMATIQUEMENT ces photos à la note créée — tu n'as PAS de "
            "paramètre photo à passer. Si l'utilisateur n'a pas précisé le "
            "chantier ni le contenu de la note, demande-le-lui avant "
            "d'appeler l'outil. Si l'utilisateur veut compléter une note "
            "déjà existante (qu'il cite par son ID), appelle plutôt "
            "`attacher_photos_a_note_existante`. Ne dis JAMAIS que tu ne "
            "peux pas voir les photos : tu n'as pas à les analyser, juste à "
            "les rattacher."
        )

    rappel = {"role": "system", "content": "\n\n".join(blocs)}

    # Position : juste avant le dernier message `user`, pas en tête de
    # conversation. Sur les échanges longs, un rappel en position 2 se retrouve
    # noyé sous N tours et le LLM se rabat sur les outils SQL ("je ne trouve
    # pas le devis") au lieu d'appeler `rechercher_dans_documents`. En collant
    # le rappel au dernier message user, la consigne reste fraîche au moment
    # où le LLM choisit son tool.
    last_user_idx = next(
        (i for i in range(len(historique) - 1, 0, -1)
         if historique[i].get("role") == "user"),
        None,
    )
    if last_user_idx is None:
        return [historique[0], rappel] + historique[1:]

    return (
        historique[:last_user_idx]
        + [rappel, historique[last_user_idx]]
        + historique[last_user_idx + 1:]
    )


def process_message(user, societe, message: str, historique: list, session_state):
    """
    Exécute la boucle de tool-calling pour un message utilisateur.

    Args:
        user: l'utilisateur Django (request.user) — seul `user.role` est lu.
        societe: la Societe du user (multi-tenant).
        message: le texte saisi par l'utilisateur.
        historique: liste de messages OpenAI (mutable). Si vide ou None,
                    un historique avec le system prompt est créé.
        session_state: dict-like mutable (typiquement request.session) où
                       l'orchestrateur stocke/récupère les ID en attente
                       de confirmation (suppression, téléchargement…).

    Returns:
        tuple(response_text: str | None,
              historique_updated: list,
              download_payload: dict | None)
    """
    if not historique:
        historique = _build_initial_historique(user)

    historique.append({"role": "user", "content": message})

    client = OpenAI()
    download_payload = None

    # `has_session_documents` = "des PDFs ont été uploadés dans la conversation
    # courante". On lit la clé éphémère (`rag_session_documents`), pas la
    # persistante (`rag_document_ids` = source de « Mes documents ») : sinon le
    # bypass du router se déclencherait à vie dès le 1er upload jamais fait.
    has_session_documents = bool((session_state or {}).get("rag_session_documents"))

    # Sélection dynamique des tools : router d'intent + catégories forcées
    # par les flux multi-tour en cours. Calculée une seule fois par message,
    # conservée pendant toute la boucle de tool-calling.
    #
    # Exception : si un PDF est uploadé en session, on bypasse le router et
    # on expose tous les tools (filtrés par rôle uniquement). Le router a
    # tendance à restreindre à une catégorie métier (ex: "devis") et le LLM
    # se rabat alors sur get_details_contenu_devis au lieu d'appeler
    # rechercher_dans_documents — même si ce dernier est dans ALWAYS_INCLUDED.
    # Avec un set complet, le LLM choisit plus naturellement le RAG.
    if has_session_documents:
        forced_categories = []
        intent_categories = None
        tools_for_user = get_tools_for_user(user)
        logger.info(
            "Chatbot route: bypass (PDF uploadé) n_tools=%d",
            len(tools_for_user),
        )
    else:
        forced_categories = _categories_forcees_par_session(session_state)
        intent_categories = route_intent(message)
        tools_for_user = get_tools_for_user(
            user,
            intent_categories=intent_categories,
            force_categories=forced_categories,
        )
        logger.info(
            "Chatbot route: intent=%s forced=%s n_tools=%d",
            intent_categories, forced_categories, len(tools_for_user),
        )

    # Quand un PDF est dispo ET que le message vise clairement ce PDF
    # (mots-clés "upload", "ce document", citation du nom de fichier...), on
    # FORCE le LLM à appeler rechercher_dans_documents au premier tour. Avec
    # 128 tools exposés, le rappel système ne suffit pas toujours : le LLM
    # hallucine ou se rabat sur get_details_contenu_devis (qui lit la base SQL
    # au lieu du PDF uploadé).
    #
    # On accepte un PDF de la conversation courante OU un ancien PDF persistant
    # (« Mes documents »), pour qu'après un reset le user puisse encore citer
    # un document par son nom et déclencher le RAG.
    has_any_documents = (
        has_session_documents
        or bool((session_state or {}).get("rag_document_ids"))
    )
    force_rag_first_call = (
        has_any_documents
        and _message_targets_uploaded_doc(message, session_state)
    )
    if force_rag_first_call:
        logger.info("Chatbot route: tool_choice forcé sur rechercher_dans_documents")

    for iteration in range(MAX_ITERATIONS):
        config = get_model_config(
            message,
            is_first_call=(iteration == 0),
            has_session_documents=has_session_documents,
        )

        api_kwargs = {
            **config,
            "tools": tools_for_user,
            "messages": _messages_for_api(historique, session_state),
        }
        if iteration == 0 and force_rag_first_call:
            api_kwargs["tool_choice"] = {
                "type": "function",
                "function": {"name": "rechercher_dans_documents"},
            }

        response = client.chat.completions.create(**api_kwargs)
        assistant_message = response.choices[0].message

        # Pas de tool call → réponse finale
        if assistant_message.tool_calls is None:
            reponse_texte = assistant_message.content
            historique.append({"role": "assistant", "content": reponse_texte})
            historique = _trim_historique(historique)
            return reponse_texte, historique, download_payload

        # Le modèle a demandé un ou plusieurs tool_calls
        historique.append({
            "role": "assistant",
            "content": assistant_message.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in assistant_message.tool_calls
            ],
        })

        for tool_call in assistant_message.tool_calls:
            nom_fonction = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)
            func = FUNCTIONS_MAP.get(nom_fonction)

            try:
                # --- Restriction de rôle ---
                # Garde-fou défensif : même si get_tools_for_user n'expose
                # pas la fonction au LLM, on revérifie ici au cas où un
                # message manipulé tenterait de forcer l'appel.
                user_role = getattr(user, "role", "")
                if user_role != "gestionnaire" and (
                    nom_fonction in GESTIONNAIRE_ONLY
                    or nom_fonction in FORBIDDEN_FOR.get(user_role, set())
                ):
                    resultat = "Cette action n'est pas accessible avec votre rôle."
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": resultat})
                    continue

                # --- Scope user forcé pour les ouvriers ---
                # Trois fonctions acceptent un nom d'employé arbitraire
                # (`get_heures_travaillees`, `get_agenda_personne`,
                # `get_taches_par_utilisateur`). Pour un ouvrier, on
                # remplace le ciblage par l'utilisateur courant via
                # `force_user`, et on retire le nom textuel pour éviter
                # toute fuite vers les données d'un collègue.
                if user_role == "ouvrier" and nom_fonction in _USER_SCOPED_FUNCTIONS:
                    arguments["force_user"] = user
                    for key in ("user_name", "nom_personne", "nom_utilisateur"):
                        arguments.pop(key, None)

                # --- CONFIRMATION SUPPRESSION CLIENT ---
                if nom_fonction == "supprimer_client":
                    resultat_brut = supprimer_client(societe, **arguments)
                    if resultat_brut.startswith("CONFIRMATION_REQUISE|"):
                        parts = resultat_brut.split("|", 2)
                        client_id = int(parts[1])
                        session_state["pending_suppression_client"] = client_id
                        resultat = parts[2]
                    else:
                        resultat = resultat_brut
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                if nom_fonction == "confirmer_suppression_client":
                    confirmation = arguments.get("confirmation", "non")
                    client_id = session_state.pop("pending_suppression_client", None)
                    if confirmation == "oui" and client_id:
                        resultat = executer_suppression_client(societe, client_id)
                    elif confirmation == "non":
                        resultat = "Suppression annulée."
                    else:
                        resultat = "Aucune suppression en attente."
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                # --- CONFIRMATION SUPPRESSION PERSONNEL ---
                if nom_fonction == "supprimer_personnel":
                    resultat_brut = supprimer_personnel(societe, **arguments)
                    if resultat_brut.startswith("CONFIRMATION_REQUISE|"):
                        parts = resultat_brut.split("|", 2)
                        user_id = int(parts[1])
                        session_state["pending_suppression_personnel"] = user_id
                        resultat = parts[2]
                    else:
                        resultat = resultat_brut
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                if nom_fonction == "confirmer_suppression_personnel":
                    confirmation = arguments.get("confirmation", "annuler")
                    user_id = session_state.pop("pending_suppression_personnel", None)
                    if confirmation in ("desactiver", "supprimer") and user_id:
                        resultat = executer_suppression_personnel(societe, user_id, mode=confirmation)
                    elif confirmation == "annuler":
                        resultat = "Suppression annulée."
                    else:
                        resultat = "Aucune suppression de personnel en attente."
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                # --- CONFIRMATION SUPPRESSION ETUDE DE COUT ---
                if nom_fonction == "supprimer_etude_de_cout":
                    resultat_brut = supprimer_etude_de_cout(societe, **arguments)
                    if resultat_brut.startswith("CONFIRMATION_REQUISE|"):
                        parts = resultat_brut.split("|", 2)
                        etude_id = int(parts[1])
                        session_state["pending_suppression_etude"] = etude_id
                        resultat = parts[2]
                    else:
                        resultat = resultat_brut
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                if nom_fonction == "confirmer_suppression_etude_de_cout":
                    confirmation = arguments.get("confirmation", "non")
                    etude_id = session_state.pop("pending_suppression_etude", None)
                    if confirmation == "oui" and etude_id:
                        resultat = executer_suppression_etude_de_cout(societe, etude_id)
                    elif confirmation == "non":
                        resultat = "Suppression annulée."
                    else:
                        resultat = "Aucune suppression d'étude en attente."
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                # --- TELECHARGEMENT DEVIS ---
                if nom_fonction == "telecharger_devis":
                    resultat_brut = telecharger_devis(societe, **arguments)
                    if resultat_brut.startswith("TROUVE|"):
                        parts = resultat_brut.split("|", 2)
                        devis_id = int(parts[1])
                        session_state["pending_download_devis_id"] = devis_id
                        resultat = parts[2]
                    else:
                        resultat = resultat_brut
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                # --- GENERATION DEVIS DEPUIS ETUDE ---
                if nom_fonction == "generer_devis_depuis_etude":
                    resultat_brut = generer_devis_depuis_etude(societe, **arguments)
                    if resultat_brut.startswith("TROUVE|"):
                        parts = resultat_brut.split("|", 2)
                        devis_id = int(parts[1])
                        session_state["pending_download_devis_id"] = devis_id
                        resultat = parts[2]
                    else:
                        resultat = resultat_brut
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                if nom_fonction == "confirmer_telechargement":
                    confirmation = arguments.get("confirmation", "non")
                    devis_id = session_state.pop("pending_download_devis_id", None)
                    if confirmation == "oui" and devis_id:
                        devis_obj = (
                            Devis.objects.filter(societe=societe, pk=devis_id)
                            .select_related("etude")
                            .first()
                        )
                        if devis_obj:
                            if devis_obj.etude_id:
                                pdf_url = reverse("generate_devis_etude", args=[devis_obj.etude_id])
                            else:
                                pdf_url = reverse("devis_pdf", args=[devis_id])
                            download_payload = {
                                "url": pdf_url,
                                "filename": f"devis_{devis_obj.reference}.pdf",
                            }
                            resultat = f"Téléchargement du devis {devis_obj.reference} lancé."
                        else:
                            resultat = "Devis introuvable."
                    elif confirmation == "non":
                        resultat = "Téléchargement annulé."
                    else:
                        resultat = "Aucun téléchargement en attente."
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                # --- CONFIRMATION SUPPRESSION DOCUMENT (Mes documents) ---
                # Tout vit dans la session (pas de DB), donc géré inline ici.
                if nom_fonction == "supprimer_document":
                    nom_doc = arguments.get("nom_document", "")
                    doc, err = _chercher_document_session(session_state, nom_doc)
                    if err:
                        resultat = err
                    else:
                        session_state["pending_suppression_document"] = doc.get("document_id")
                        if hasattr(session_state, "modified"):
                            session_state.modified = True
                        resultat = (
                            f"Document trouvé : « {doc.get('nom', '?')} ». "
                            "Confirmez-vous la suppression définitive de ce document ?"
                        )
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                if nom_fonction == "confirmer_suppression_document":
                    confirmation = arguments.get("confirmation", "non")
                    document_id = session_state.pop("pending_suppression_document", None)
                    if hasattr(session_state, "modified"):
                        session_state.modified = True
                    if confirmation == "oui" and document_id:
                        resultat = _supprimer_document_session(session_state, document_id)
                    elif confirmation == "non":
                        resultat = "Suppression annulée."
                    else:
                        resultat = "Aucune suppression de document en attente."
                    historique.append({"role": "tool", "tool_call_id": tool_call.id, "content": str(resultat)})
                    continue

                # --- AJOUT NOTE / ATTACHE PHOTOS ---
                # Les photos uploadées via le bouton + du chatbot sont mises
                # en attente dans `session_state["pending_photos"]` par la vue
                # `chatbot_upload_photo`. On les consomme ici (pop) au moment
                # où le LLM décide de créer/compléter une note.
                if nom_fonction in (
                    "ajouter_note_technique",
                    "attacher_photos_a_note_existante",
                ):
                    pending = session_state.pop("pending_photos", []) or []
                    arguments["pending_photos"] = pending
                    if nom_fonction == "ajouter_note_technique":
                        arguments["auteur"] = user
                    if hasattr(session_state, "modified"):
                        session_state.modified = True
                    if func is not None:
                        resultat = func(societe, **arguments)
                    else:
                        resultat = f"Fonction '{nom_fonction}' non disponible."
                    historique.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(resultat),
                    })
                    continue

                # --- LOGIQUE D'ADAPTATION RAG vs SQL ---
                if nom_fonction == "rechercher_dans_documents":
                    rag = apps.get_app_config("core").rag_service
                    devis_id = arguments.get("devis_id")
                    facture_id = arguments.get("facture_id")
                    nom_doc_cible = (arguments.get("nom_document") or "").strip()

                    # Pool unifié = tous les documents disponibles pour le user
                    # (`rag_document_ids` est un superset de `rag_session_documents`
                    # car chaque upload est ajouté aux deux). On ne fait plus de
                    # OR exclusif session/persistant : sinon, dès qu'un fichier
                    # est uploadé dans la conversation, le RAG ignore tout
                    # « Mes documents » → questions ciblées sur un ancien PDF
                    # renvoyaient les chunks de l'upload courant.
                    all_documents = session_state.get("rag_document_ids") or []
                    document_ids = [
                        d["document_id"]
                        for d in all_documents
                        if isinstance(d, dict) and d.get("document_id")
                    ]

                    # Le LLM a ciblé un fichier précis via `nom_document`. On
                    # résout par ordre :
                    #   1) un PDF uploadé en session (Mes documents) → scope
                    #      Chroma sur `document_id` ;
                    #   2) sinon, un numéro de facture/avoir (FA-/AV-) → on
                    #      résout en `facture_id` via SQL et on scope dessus ;
                    #   3) sinon, on remonte l'erreur (rester strict évite que
                    #      le LLM croie chercher dans X mais lise tout autre
                    #      chose en fallback large).
                    target_document_id = None
                    if nom_doc_cible:
                        doc, err = _chercher_document_session(session_state, nom_doc_cible)
                        if not err:
                            target_document_id = doc["document_id"]
                            devis_id = None
                            facture_id = None
                        else:
                            factures_resolues = _chercher_factures_par_nom(societe, nom_doc_cible)
                            if factures_resolues:
                                # Liste à 1 élément (numéro précis) ou N (toutes
                                # les factures d'un client). RAGService gère les
                                # deux cas via $in.
                                facture_id = factures_resolues
                                devis_id = None
                                target_document_id = None
                            else:
                                historique.append({
                                    "role": "tool",
                                    "tool_call_id": tool_call.id,
                                    "content": err,
                                })
                                continue

                    # `facture_id` peut être un int (passé tel quel par le LLM
                    # depuis un appel précédent) ou une liste (résolue depuis
                    # `nom_document`). On le passe brut, RAGService normalise.
                    resultat = rag.rechercher(
                        question=arguments.get("question"),
                        societe_id=societe.id,
                        devis_id=int(devis_id) if devis_id is not None else None,
                        facture_id=facture_id,
                        document_ids=document_ids or None,
                        target_document_id=target_document_id,
                    )
                elif func:
                    resultat = func(societe, **arguments)
                else:
                    resultat = f"Fonction '{nom_fonction}' non disponible."
            except Exception as e:
                resultat = f"Erreur lors de l'exécution de {nom_fonction}: {str(e)}"

            historique.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": str(resultat),
            })

    # Sortie de la boucle sans réponse finale
    raise RuntimeError("Trop d'appels successifs.")


# =====================================================================
# PSEUDO-STREAMING (Stratégie A)
# =====================================================================
#
# La réponse complète est obtenue via process_message (appel non-streamé,
# avec toute la boucle de tool-calling), puis re-débitée mot par mot avec
# un petit délai pour donner un effet "machine à écrire" côté client.
#
# Pas de gain de latence réel : la première bulle s'affichera après le
# même temps qu'aujourd'hui. C'est uniquement un confort de lecture
# (le user voit que ça avance au lieu d'attendre un bloc figé).
# =====================================================================

# Découpe en mots tout en conservant les espaces et retours à la ligne
# d'origine — chaque "morceau" = un mot + son blanc terminal, ou bien
# un bloc de blancs purs.
_TOKEN_PATTERN = re.compile(r"\S+\s*|\s+")


def stream_tokens(text: str, delay: float = 0.08):
    """Yield le texte mot par mot avec un petit délai entre chaque émission."""
    if not text:
        return
    for morceau in _TOKEN_PATTERN.findall(text):
        yield morceau
        if delay:
            time.sleep(delay)
