# core/services/chatbot_tools.py
# ============================================================
# Schémas OpenAI (TOOLS) et mapping nom → fonction (FUNCTIONS_MAP)
# pour le chatbot.
# ============================================================

from core.utils.decorators import audit_tool_call
from core.services.chatbot_functions import (
    # Chantiers
    get_chantiers_par_statut,
    get_chantier_details,
    get_chantiers_par_date,
    get_rentabilite_chantier,
    get_chantiers_incomplets,
    get_heures_travaillees,
    creer_chantier,
    modifier_statut_chantier,
    assigner_responsable_chantier,
    # Clients
    get_liste_clients,
    get_infos_client,
    get_clients_par_ville,
    get_statistiques_clients,
    creer_client,
    modifier_client,
    supprimer_client,
    executer_suppression_client,
    # Marges
    get_coefficient_marge,
    # Coûts supplémentaires
    get_couts_supplementaires,
    ajouter_depense_chantier,
    # Devis
    get_liste_devis,
    get_statut_devis,
    get_statistiques_devis,
    get_devis_a_relancer,
    get_devis_par_mois,
    telecharger_devis,
    confirmer_telechargement,
    get_details_contenu_devis,
    get_besoin_materiau,
    verifier_prix_unitaire,
    # Equipes
    get_composition_equipe,
    get_equipe_par_chef,
    trouver_equipe_de_membre,
    creer_equipe,
    modifier_equipe,
    supprimer_equipe,
    # Prestations EDC
    get_prestations_etude,
    get_prestations_avec_prix_specifique,
    get_volume_prestation_totale,
    ajouter_prestation,
    delete_prestation,
    # Etudes de cout
    get_etudes_actives,
    get_etude_par_client,
    get_etudes_obsoletes,
    creer_etude_de_cout,
    modifier_ligne_etude,
    modifier_infos_etude,
    ajouter_prestation_a_etude,
    supprimer_etude_de_cout,
    executer_suppression_etude_de_cout,
    generer_devis_depuis_etude,
    # Factures
    get_factures_en_retard,
    get_bilan_financier,
    get_factures_client,
    get_factures_par_statut,
    get_tva_a_prevoir,
    get_liste_avoirs,
    verifier_facturation_etude,
    # Fournitures
    get_prix_fourniture,
    calculer_cout_fournitures,
    chercher_fourniture_par_usage,
    get_depenses_fournitures_chantier,
    get_achats_par_fournisseur,
    get_achats_recents,
    # Frais de déplacement
    calculer_forfait_deplacement,
    get_info_panier_repas,
    get_zones_deplacement_triees,
    # Matériel
    calculer_cout_materiel,
    get_catalogue_materiel,
    comparer_prix_materiel,
    get_utilisation_materiel_chantier,
    get_materiel_par_date,
    get_frequence_utilisation,
    # Matières premières
    get_alerte_stock_matieres,
    get_valeur_stock_total,
    get_consommation_matiere,
    # Notes
    get_notes_chantier,
    get_notes_confidentielles,
    chercher_dans_notes,
    ajouter_note_technique,
    attacher_photos_a_note_existante,
    modifier_note,
    supprimer_note,
    # Personnel
    calculer_cout_salarial,
    get_liste_personnel,
    get_personnel_par_poste,
    get_statistiques_salaires,
    creer_personnel,
    modifier_personnel,
    supprimer_personnel,
    executer_suppression_personnel,
    # Planning matériel
    get_planning_engin,
    verifier_conflits_planning,
    get_mouvements_materiel,
    # Planning personnel
    get_agenda_personne,
    get_equipe_sur_chantier,
    verifier_conflits_personnel,
    affecter_personnel_planning,
    # Prestations (global)
    get_cout_revient_prestation,
    verifier_besoin_humain_prestation,
    get_prestations_par_unite,
    get_prestations_incompletes,
    lister_prestations,
    # Prix
    get_prix_ttc_article,
    get_articles_par_tva,
    estimer_cout_volume,
    # Main d'oeuvre
    get_tarif_facturation_role,
    get_marge_horaire_role,
    verifier_anomalies_tarifs,
    # Saisie heures
    get_total_paniers_repas,
    get_cout_humain_chantier,
    verifier_anomalies_saisie_heures,
    # Tâches
    get_taches_par_utilisateur,
    get_taches_non_assignees,
    chercher_tache,
    # Taxes
    get_valeur_taxe,
    ventiler_montant_ttc,
    suggerer_taxe_par_activite,
    # Trésorerie
    get_solde_facture,
    get_encaissements_par_periode,
    # RH
    get_alertes_contrats,
    get_contact_urgence_employe,
    # Catégories EDC
    lister_categories_edc,
    modifier_categorie_edc,
    supprimer_categorie_edc,
    # Unités de mesure
    lister_unites,
    creer_unite,
    modifier_unite,
    supprimer_unite,
)


# =====================================================================
# CATEGORISATION DES TOOLS PAR DOMAINE METIER
# =====================================================================
# OpenAI plafonne à 128 tools par appel. Plutôt que tout exposer, un
# router (chatbot_router.route_intent) sélectionne 1-3 catégories en
# fonction du message utilisateur, et seules les tools de ces catégories
# sont passées à l'API. Les confirmer_* et la recherche RAG sont
# toujours inclus (cf. ALWAYS_INCLUDED).
TOOL_CATEGORIES = {
    "chantiers": {
        "get_chantiers_par_statut", "get_chantier_details", "get_chantiers_par_date",
        "get_rentabilite_chantier", "get_chantiers_incomplets", "get_heures_travaillees",
        "creer_chantier", "modifier_statut_chantier", "assigner_responsable_chantier",
        "get_couts_supplementaires", "ajouter_depense_chantier",
        "get_cout_humain_chantier",
    },
    "clients": {
        "get_liste_clients", "get_infos_client", "get_clients_par_ville",
        "get_statistiques_clients", "creer_client", "modifier_client",
        "supprimer_client",
    },
    "devis": {
        "get_liste_devis", "get_statut_devis", "get_statistiques_devis",
        "get_devis_a_relancer", "get_devis_par_mois", "telecharger_devis",
        "get_details_contenu_devis", "get_besoin_materiau", "verifier_prix_unitaire",
        # Cross-catégorie : "génère le devis de l'étude X" tombe souvent sous
        # l'intent "devis" alors que la fonction touche aussi etudes_de_cout.
        "generer_devis_depuis_etude",
    },
    "etudes_de_cout": {
        "get_etudes_actives", "get_etude_par_client", "get_etudes_obsoletes",
        "creer_etude_de_cout", "modifier_ligne_etude", "modifier_infos_etude",
        "ajouter_prestation_a_etude", "supprimer_etude_de_cout",
        "generer_devis_depuis_etude",
        "get_prestations_etude", "get_prestations_avec_prix_specifique",
        "get_volume_prestation_totale",
        "verifier_facturation_etude",
    },
    "factures_treso": {
        "get_factures_en_retard", "get_bilan_financier", "get_factures_client",
        "get_factures_par_statut", "get_tva_a_prevoir", "get_liste_avoirs",
        "get_solde_facture", "get_encaissements_par_periode",
    },
    "personnel_rh": {
        "calculer_cout_salarial", "get_liste_personnel", "get_personnel_par_poste",
        "get_statistiques_salaires", "creer_personnel", "modifier_personnel",
        "supprimer_personnel",
        "get_composition_equipe", "get_equipe_par_chef", "trouver_equipe_de_membre",
        "creer_equipe", "modifier_equipe", "supprimer_equipe",
        "get_alertes_contrats", "get_contact_urgence_employe",
    },
    "planning": {
        "get_planning_engin", "verifier_conflits_planning", "get_mouvements_materiel",
        "get_agenda_personne", "get_equipe_sur_chantier", "verifier_conflits_personnel",
        "affecter_personnel_planning",
    },
    "fournitures_materiel": {
        "get_prix_fourniture", "calculer_cout_fournitures", "chercher_fourniture_par_usage",
        "get_depenses_fournitures_chantier", "get_achats_par_fournisseur", "get_achats_recents",
        "calculer_cout_materiel", "get_catalogue_materiel", "comparer_prix_materiel",
        "get_utilisation_materiel_chantier", "get_materiel_par_date", "get_frequence_utilisation",
        "get_alerte_stock_matieres", "get_valeur_stock_total", "get_consommation_matiere",
        "calculer_forfait_deplacement", "get_info_panier_repas", "get_zones_deplacement_triees",
    },
    "prestations_prix": {
        "get_cout_revient_prestation", "verifier_besoin_humain_prestation",
        "get_prestations_par_unite", "get_prestations_incompletes",
        "lister_prestations", "ajouter_prestation", "delete_prestation",
        "get_prix_ttc_article", "get_articles_par_tva", "estimer_cout_volume",
        "get_tarif_facturation_role", "get_marge_horaire_role", "verifier_anomalies_tarifs",
        "get_coefficient_marge",
    },
    "saisie_heures": {
        "get_total_paniers_repas", "verifier_anomalies_saisie_heures",
    },
    "notes_taches": {
        "get_notes_chantier", "get_notes_confidentielles", "chercher_dans_notes",
        "ajouter_note_technique", "attacher_photos_a_note_existante",
        "modifier_note", "supprimer_note",
        "get_taches_par_utilisateur", "get_taches_non_assignees", "chercher_tache",
    },
    "config_societe": {
        "lister_categories_edc", "modifier_categorie_edc", "supprimer_categorie_edc",
        "lister_unites", "creer_unite", "modifier_unite", "supprimer_unite",
        "get_valeur_taxe", "ventiler_montant_ttc", "suggerer_taxe_par_activite",
    },
}

# Tools toujours exposés, peu importe l'intent du router :
# - rechercher_dans_documents : le system prompt impose de l'appeler dès qu'un
#   PDF est mentionné, indépendamment du sujet métier.
# - confirmer_* : flux multi-tour ; quand le user répond "oui" à un message
#   qui demandait confirmation, le LLM doit pouvoir rappeler le confirmer
#   correspondant même si le router ne flag pas la catégorie.
ALWAYS_INCLUDED = {
    "rechercher_dans_documents",
    "supprimer_document",
    "confirmer_suppression_document",
    "confirmer_suppression_client",
    "confirmer_suppression_personnel",
    "confirmer_suppression_etude_de_cout",
    "confirmer_telechargement",
}


# Fonctions réservées aux gestionnaires
GESTIONNAIRE_ONLY = {
    "creer_client", "modifier_client", "supprimer_client", "confirmer_suppression_client",
    "creer_personnel", "modifier_personnel", "supprimer_personnel", "confirmer_suppression_personnel",
    "modifier_categorie_edc", "supprimer_categorie_edc",
    "creer_unite", "modifier_unite", "supprimer_unite",
    "creer_etude_de_cout", "modifier_ligne_etude", "modifier_infos_etude",
    "ajouter_prestation_a_etude", "supprimer_etude_de_cout",
    "confirmer_suppression_etude_de_cout", "generer_devis_depuis_etude",
    # En suspens : à requalifier (conducteur ?) après confirmation produit
    "affecter_personnel_planning",
}


# Fonctions interdites par rôle (au-delà de GESTIONNAIRE_ONLY).
# Cumulatif : `gestionnaire` n'a aucune restriction supplémentaire ;
# les autres rôles voient `GESTIONNAIRE_ONLY` ∪ `FORBIDDEN_FOR[role]` retirés.
#
# Couvre les LECTURES sensibles (montants, prix, marges, RH stratégique,
# notes confidentielles) et les écritures secondaires non couvertes par
# GESTIONNAIRE_ONLY.
FORBIDDEN_FOR = {
    "ouvrier": {
        # Finances / trésorerie
        "get_factures_en_retard", "get_bilan_financier", "get_factures_client",
        "get_factures_par_statut",
        "get_tva_a_prevoir", "get_liste_avoirs", "get_solde_facture",
        "get_encaissements_par_periode", "verifier_facturation_etude",
        # Prix / marges / coûts
        "get_coefficient_marge", "get_rentabilite_chantier",
        "get_cout_revient_prestation", "lister_prestations",
        "get_prix_ttc_article", "get_articles_par_tva", "estimer_cout_volume",
        "get_tarif_facturation_role", "get_marge_horaire_role",
        "verifier_anomalies_tarifs", "verifier_prix_unitaire",
        "get_prix_fourniture", "calculer_cout_fournitures",
        "comparer_prix_materiel", "calculer_cout_materiel",
        "get_cout_humain_chantier",
        "ventiler_montant_ttc", "suggerer_taxe_par_activite", "get_valeur_taxe",
        "get_valeur_stock_total",
        "calculer_forfait_deplacement", "get_zones_deplacement_triees",
        # Achats fournitures (montants)
        "get_depenses_fournitures_chantier", "get_achats_par_fournisseur",
        "get_achats_recents",
        # Salaires / RH stratégique
        "calculer_cout_salarial", "get_statistiques_salaires",
        "get_alertes_contrats", "get_contact_urgence_employe",
        "get_liste_personnel", "get_personnel_par_poste",
        # Études de coût (lectures)
        "get_etudes_actives", "get_etude_par_client", "get_etudes_obsoletes",
        "get_prestations_etude", "get_prestations_avec_prix_specifique",
        "get_volume_prestation_totale",
        # Devis (lectures)
        "get_liste_devis", "get_statut_devis", "get_statistiques_devis",
        "get_devis_a_relancer", "get_devis_par_mois", "telecharger_devis",
        "confirmer_telechargement", "get_details_contenu_devis",
        "get_besoin_materiau",
        # Clients (vue commerciale)
        "get_liste_clients", "get_infos_client", "get_clients_par_ville",
        "get_statistiques_clients",
        # Notes confidentielles
        "get_notes_confidentielles",
        # Vue large des chantiers + montants
        "get_chantiers_par_statut", "get_chantiers_par_date",
        "get_chantiers_incomplets", "get_couts_supplementaires",
        "ajouter_depense_chantier",
        # Écritures non couvertes par GESTIONNAIRE_ONLY
        "creer_chantier", "modifier_statut_chantier", "assigner_responsable_chantier",
        "creer_equipe", "modifier_equipe", "supprimer_equipe",
        "ajouter_prestation", "delete_prestation",
        # Anomalies admin
        "verifier_anomalies_saisie_heures",
        # Config société (lecture)
        "lister_categories_edc", "lister_unites",
    },
    "chef": {
        # Finances / trésorerie
        "get_factures_en_retard", "get_bilan_financier", "get_factures_client",
        "get_factures_par_statut",
        "get_tva_a_prevoir", "get_liste_avoirs", "get_solde_facture",
        "get_encaissements_par_periode", "verifier_facturation_etude",
        # Prix / marges / coûts
        "get_coefficient_marge", "get_rentabilite_chantier",
        "get_cout_revient_prestation", "lister_prestations",
        "get_prix_ttc_article", "get_articles_par_tva", "estimer_cout_volume",
        "get_tarif_facturation_role", "get_marge_horaire_role",
        "verifier_anomalies_tarifs", "verifier_prix_unitaire",
        "get_prix_fourniture", "calculer_cout_fournitures",
        "comparer_prix_materiel", "calculer_cout_materiel",
        "get_cout_humain_chantier",
        "ventiler_montant_ttc", "suggerer_taxe_par_activite", "get_valeur_taxe",
        "get_valeur_stock_total",
        # Achats fournitures (montants)
        "get_depenses_fournitures_chantier", "get_achats_par_fournisseur",
        "get_achats_recents",
        # Salaires / RH stratégique
        "calculer_cout_salarial", "get_statistiques_salaires",
        "get_alertes_contrats",
        # Études de coût (lectures)
        "get_etudes_actives", "get_etude_par_client", "get_etudes_obsoletes",
        "get_prestations_etude", "get_prestations_avec_prix_specifique",
        "get_volume_prestation_totale",
        # Devis (contenu chiffré uniquement — listes restent accessibles)
        "get_statistiques_devis", "telecharger_devis", "confirmer_telechargement",
        "get_details_contenu_devis", "get_besoin_materiau",
        # Notes confidentielles
        "get_notes_confidentielles",
        # Coûts supplémentaires (montants — chef peut consulter mais pas ajouter)
        "ajouter_depense_chantier",
        # Écritures non couvertes par GESTIONNAIRE_ONLY
        "creer_chantier", "assigner_responsable_chantier",
        "ajouter_prestation", "delete_prestation",
    },
    "conducteur": {
        # Finances très haut niveau (compta)
        "get_bilan_financier", "get_tva_a_prevoir", "get_liste_avoirs",
        "get_encaissements_par_periode",
        # RH stratégique
        "get_statistiques_salaires", "get_alertes_contrats",
        # Notes confidentielles
        "get_notes_confidentielles",
    },
}


def forbidden_for_role(role: str) -> set:
    """Renvoie l'ensemble des noms de fonctions interdits pour un rôle.

    Cumule `GESTIONNAIRE_ONLY` (sauf pour gestionnaire) et `FORBIDDEN_FOR[role]`.
    """
    if role == "gestionnaire":
        return set()
    return GESTIONNAIRE_ONLY | FORBIDDEN_FOR.get(role, set())


FUNCTIONS_MAP = {
    # Chantiers
    "get_chantiers_par_statut": get_chantiers_par_statut,
    "get_chantier_details": get_chantier_details,
    "get_chantiers_par_date": get_chantiers_par_date,
    "get_rentabilite_chantier": get_rentabilite_chantier,
    "get_chantiers_incomplets": get_chantiers_incomplets,
    "get_heures_travaillees": get_heures_travaillees,
    "creer_chantier": creer_chantier,
    "modifier_statut_chantier": modifier_statut_chantier,
    "assigner_responsable_chantier": assigner_responsable_chantier,
    # Clients
    "get_liste_clients": get_liste_clients,
    "get_infos_client": get_infos_client,
    "get_clients_par_ville": get_clients_par_ville,
    "get_statistiques_clients": get_statistiques_clients,
    "creer_client": creer_client,
    "modifier_client": modifier_client,
    "supprimer_client": supprimer_client,
    "confirmer_suppression_client": None,  # géré dans l'orchestrateur
    # Marges
    "get_coefficient_marge": get_coefficient_marge,
    # Coûts supplémentaires
    "get_couts_supplementaires": get_couts_supplementaires,
    "ajouter_depense_chantier": ajouter_depense_chantier,
    # Devis
    "get_liste_devis": get_liste_devis,
    "get_statut_devis": get_statut_devis,
    "get_statistiques_devis": get_statistiques_devis,
    "get_devis_a_relancer": get_devis_a_relancer,
    "get_devis_par_mois": get_devis_par_mois,
    "telecharger_devis": telecharger_devis,
    "confirmer_telechargement": None,  # géré dans l'orchestrateur
    "get_details_contenu_devis": get_details_contenu_devis,
    "get_besoin_materiau": get_besoin_materiau,
    "verifier_prix_unitaire": verifier_prix_unitaire,
    # Equipes
    "get_composition_equipe": get_composition_equipe,
    "get_equipe_par_chef": get_equipe_par_chef,
    "trouver_equipe_de_membre": trouver_equipe_de_membre,
    "creer_equipe": creer_equipe,
    "modifier_equipe": modifier_equipe,
    "supprimer_equipe": supprimer_equipe,
    # Prestations EDC
    "get_prestations_etude": get_prestations_etude,
    "get_prestations_avec_prix_specifique": get_prestations_avec_prix_specifique,
    "get_volume_prestation_totale": get_volume_prestation_totale,
    # Etudes de cout
    "get_etudes_actives": get_etudes_actives,
    "get_etude_par_client": get_etude_par_client,
    "get_etudes_obsoletes": get_etudes_obsoletes,
    "creer_etude_de_cout": creer_etude_de_cout,
    "modifier_ligne_etude": modifier_ligne_etude,
    "modifier_infos_etude": modifier_infos_etude,
    "ajouter_prestation_a_etude": ajouter_prestation_a_etude,
    "supprimer_etude_de_cout": supprimer_etude_de_cout,
    "confirmer_suppression_etude_de_cout": None,  # géré dans l'orchestrateur
    "generer_devis_depuis_etude": None,  # géré dans l'orchestrateur (flux TROUVE|...)
    # Factures
    "get_factures_en_retard": get_factures_en_retard,
    "get_bilan_financier": get_bilan_financier,
    "get_factures_client": get_factures_client,
    "get_factures_par_statut": get_factures_par_statut,
    "get_tva_a_prevoir": get_tva_a_prevoir,
    "get_liste_avoirs": get_liste_avoirs,
    "verifier_facturation_etude": verifier_facturation_etude,
    # Fournitures
    "get_prix_fourniture": get_prix_fourniture,
    "calculer_cout_fournitures": calculer_cout_fournitures,
    "chercher_fourniture_par_usage": chercher_fourniture_par_usage,
    "get_depenses_fournitures_chantier": get_depenses_fournitures_chantier,
    "get_achats_par_fournisseur": get_achats_par_fournisseur,
    "get_achats_recents": get_achats_recents,
    # Frais de déplacement
    "calculer_forfait_deplacement": calculer_forfait_deplacement,
    "get_info_panier_repas": get_info_panier_repas,
    "get_zones_deplacement_triees": get_zones_deplacement_triees,
    # Matériel
    "calculer_cout_materiel": calculer_cout_materiel,
    "get_catalogue_materiel": get_catalogue_materiel,
    "comparer_prix_materiel": comparer_prix_materiel,
    "get_utilisation_materiel_chantier": get_utilisation_materiel_chantier,
    "get_materiel_par_date": get_materiel_par_date,
    "get_frequence_utilisation": get_frequence_utilisation,
    # Matières premières
    "get_alerte_stock_matieres": get_alerte_stock_matieres,
    "get_valeur_stock_total": get_valeur_stock_total,
    "get_consommation_matiere": get_consommation_matiere,
    # Notes
    "get_notes_chantier": get_notes_chantier,
    "get_notes_confidentielles": get_notes_confidentielles,
    "chercher_dans_notes": chercher_dans_notes,
    "ajouter_note_technique": ajouter_note_technique,
    "attacher_photos_a_note_existante": attacher_photos_a_note_existante,
    "modifier_note": modifier_note,
    "supprimer_note": supprimer_note,
    # Personnel
    "calculer_cout_salarial": calculer_cout_salarial,
    "get_liste_personnel": get_liste_personnel,
    "get_personnel_par_poste": get_personnel_par_poste,
    "get_statistiques_salaires": get_statistiques_salaires,
    "creer_personnel": creer_personnel,
    "modifier_personnel": modifier_personnel,
    "supprimer_personnel": supprimer_personnel,
    "confirmer_suppression_personnel": None,  # géré dans l'orchestrateur
    # Planning matériel
    "get_planning_engin": get_planning_engin,
    "verifier_conflits_planning": verifier_conflits_planning,
    "get_mouvements_materiel": get_mouvements_materiel,
    # Planning personnel
    "get_agenda_personne": get_agenda_personne,
    "get_equipe_sur_chantier": get_equipe_sur_chantier,
    "verifier_conflits_personnel": verifier_conflits_personnel,
    "affecter_personnel_planning": affecter_personnel_planning,
    # Prestations (global)
    "get_cout_revient_prestation": get_cout_revient_prestation,
    "verifier_besoin_humain_prestation": verifier_besoin_humain_prestation,
    "get_prestations_par_unite": get_prestations_par_unite,
    "get_prestations_incompletes": get_prestations_incompletes,
    "lister_prestations": lister_prestations,
    "ajouter_prestation": ajouter_prestation,
    "delete_prestation": delete_prestation,
    # Prix
    "get_prix_ttc_article": get_prix_ttc_article,
    "get_articles_par_tva": get_articles_par_tva,
    "estimer_cout_volume": estimer_cout_volume,
    # Main d'oeuvre
    "get_tarif_facturation_role": get_tarif_facturation_role,
    "get_marge_horaire_role": get_marge_horaire_role,
    "verifier_anomalies_tarifs": verifier_anomalies_tarifs,
    # Saisie heures
    "get_total_paniers_repas": get_total_paniers_repas,
    "get_cout_humain_chantier": get_cout_humain_chantier,
    "verifier_anomalies_saisie_heures": verifier_anomalies_saisie_heures,
    # Tâches
    "get_taches_par_utilisateur": get_taches_par_utilisateur,
    "get_taches_non_assignees": get_taches_non_assignees,
    "chercher_tache": chercher_tache,
    # Taxes
    "get_valeur_taxe": get_valeur_taxe,
    "ventiler_montant_ttc": ventiler_montant_ttc,
    "suggerer_taxe_par_activite": suggerer_taxe_par_activite,
    # Trésorerie
    "get_solde_facture": get_solde_facture,
    "get_encaissements_par_periode": get_encaissements_par_periode,
    # RH
    "get_alertes_contrats": get_alertes_contrats,
    "get_contact_urgence_employe": get_contact_urgence_employe,
    # Catégories EDC
    "lister_categories_edc": lister_categories_edc,
    "modifier_categorie_edc": modifier_categorie_edc,
    "supprimer_categorie_edc": supprimer_categorie_edc,
    # Unités de mesure
    "lister_unites": lister_unites,
    "creer_unite": creer_unite,
    "modifier_unite": modifier_unite,
    "supprimer_unite": supprimer_unite,
    # Documents uploadés (Mes documents) — flux géré dans l'orchestrateur
    # car la logique opère sur session_state + ChromaDB.
    "supprimer_document": None,
    "confirmer_suppression_document": None,
}


# Application centralisée du décorateur d'audit sur toutes les fonctions
# dispatchées par le chatbot (None reste None pour les flux gérés dans l'orchestrateur).
FUNCTIONS_MAP = {
    name: audit_tool_call(fn) for name, fn in FUNCTIONS_MAP.items()
}


# =====================================================================
# TOOLS SCHEMA
# =====================================================================

def _tool(name, desc, props=None, required=None):
    """Helper pour générer un schema de tool sans répéter le boilerplate."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": props or {},
                "required": required or [],
            },
        },
    }


def _str(name, desc):
    return {name: {"type": "string", "description": desc}}


def _num(name, desc):
    return {name: {"type": "number", "description": desc}}


TOOLS = [
    # --- CHANTIERS ---
    _tool("get_chantiers_par_statut", "Liste les chantiers par statut.",
          {"statut": {"type": "string", "enum": ["en_cours", "termine", "brouillon", "archive"]}}, ["statut"]),
    _tool("get_chantier_details", "Détails d'un chantier par son nom.", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("get_chantiers_par_date", "Les 3 chantiers les plus récents."),
    _tool("get_rentabilite_chantier", "Marge d'un chantier (vente - coût).", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("get_chantiers_incomplets", "Chantiers en brouillon (à compléter)."),
    _tool("get_heures_travaillees", "Total heures d'un employé.", _str("user_name", "Nom de l'employé"), ["user_name"]),
    _tool("creer_chantier", "Crée un nouveau chantier.",
          {**_str("titre", "Titre du chantier"), **_str("client", "Nom du client"),
           **_str("description", "Description"), **_str("prix", "Prix de vente"), **_str("adresse", "Adresse")},
          ["titre", "client"]),
    _tool("modifier_statut_chantier", "Modifie le statut d'un chantier.",
          {**_str("nom_ou_id", "Nom/ID du chantier"),
           "nouveau_statut": {"type": "string", "enum": ["brouillon", "en_cours", "termine", "cloture", "archive"]}},
          ["nom_ou_id", "nouveau_statut"]),
    _tool("assigner_responsable_chantier", "Assigne un responsable à un chantier.",
          {**_str("nom_ou_id", "Nom/ID du chantier"), **_str("nouveau_responsable", "Nom du responsable")},
          ["nom_ou_id", "nouveau_responsable"]),

    # --- CLIENTS ---
    _tool("get_liste_clients", "Liste tous les clients avec filtre optionnel par type.",
          _str("type_client", "Filtre par type : 'professionnel', 'particulier', 'public', 'pro' ou vide pour tous")),
    _tool("get_infos_client", "Infos complètes d'un client (identité + coordonnées : tél, email, adresse).", _str("nom_client", "Nom ou prénom du client"), ["nom_client"]),
    _tool("get_clients_par_ville", "Clients d'une ville.", _str("ville", "Nom de la ville"), ["ville"]),
    _tool("get_statistiques_clients", "Répartition particuliers/professionnels/publics."),
    _tool("creer_client", "Crée un nouveau client.",
          {**_str("type_client", "Type : professionnel, particulier ou public"),
           **_str("nom", "Nom ou raison sociale du client"),
           **_str("email", "Adresse email (optionnel)"),
           **_str("site_web", "URL du site web (optionnel)"),
           **_str("telephone", "Numéro de téléphone (optionnel)"),
           **_str("adresse", "Adresse postale (optionnel)"),
           **_str("siret", "Numéro SIRET à 14 chiffres (optionnel)")},
          ["type_client", "nom"]),
    _tool("modifier_client", "Modifie un client existant (gestionnaire uniquement). Seuls les champs fournis sont mis à jour.",
          {**_str("nom_ou_numero", "Nom, raison sociale ou numéro du client à modifier"),
           **_str("nouveau_nom", "Nouveau nom ou raison sociale (optionnel)"),
           **_str("email", "Nouvel email (optionnel)"),
           **_str("telephone", "Nouveau téléphone (optionnel)"),
           **_str("adresse", "Nouvelle adresse (optionnel)"),
           **_str("siret", "Nouveau SIRET (optionnel)"),
           **_str("site_web", "Nouveau site web (optionnel)")},
          ["nom_ou_numero"]),
    _tool("supprimer_client", "Recherche un client pour suppression et demande confirmation à l'utilisateur (gestionnaire uniquement). Ne supprime PAS directement.",
          _str("nom_ou_numero", "Nom, raison sociale ou numéro du client à supprimer"),
          ["nom_ou_numero"]),
    _tool("confirmer_suppression_client", "Exécute la suppression du client après confirmation explicite de l'utilisateur. Appeler UNIQUEMENT quand l'utilisateur a confirmé vouloir supprimer.",
          {"confirmation": {"type": "string", "enum": ["oui", "non"], "description": "Réponse de l'utilisateur : 'oui' pour confirmer, 'non' pour annuler"}},
          ["confirmation"]),

    # --- MARGES ---
    _tool("get_coefficient_marge", "Pourcentage d'une marge.", _str("nom_marge", "Nom de la marge")),

    # --- COUTS SUPPLEMENTAIRES ---
    _tool("get_couts_supplementaires", "Frais supplémentaires d'un chantier.", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("ajouter_depense_chantier", "Ajoute une dépense (coût supplémentaire) à un chantier.",
          {**_str("nom_ou_id", "Nom/ID du chantier"), **_str("montant", "Montant HT en euros"), **_str("description", "Description de la dépense")},
          ["nom_ou_id", "montant", "description"]),

    # --- DEVIS ---
    _tool("get_liste_devis", "Liste tous les devis (tous statuts, validés ou en attente).", _str("statut", "Filtre : 'tous', 'valide' ou 'en_attente' (défaut : tous)")),
    _tool("get_statut_devis", "Statut d'un devis.", _str("reference_ou_id", "Référence ou ID"), ["reference_ou_id"]),
    _tool("get_statistiques_devis", "Taux de conversion des devis."),
    _tool("get_devis_a_relancer", "Devis non validés."),
    _tool("get_devis_par_mois", "Devis créés un mois donné.", {**_str("mois", "Mois (01-12)"), **_str("annee", "Année")}, ["mois"]),
    _tool("telecharger_devis", "Recherche un devis pour téléchargement et demande confirmation à l'utilisateur. Ne télécharge PAS directement.",
          _str("reference_ou_id", "Référence du devis, ID ou nom du client"),
          ["reference_ou_id"]),
    _tool("confirmer_telechargement", "Déclenche le téléchargement du devis après confirmation explicite de l'utilisateur. Appeler UNIQUEMENT quand l'utilisateur a confirmé vouloir télécharger.",
          {"confirmation": {"type": "string", "enum": ["oui", "non"], "description": "Réponse de l'utilisateur : 'oui' pour télécharger, 'non' pour annuler"}},
          ["confirmation"]),
    _tool("get_details_contenu_devis", "Articles d'un devis. Accepte une référence (ex: DEV-001) OU un nom de client (ex: Moreau).", _str("reference_devis", "Référence du devis ou nom du client"), ["reference_devis"]),
    _tool("get_besoin_materiau", "Quantité totale d'un matériau dans les devis.", _str("nom_materiau", "Nom du matériau"), ["nom_materiau"]),
    _tool("verifier_prix_unitaire", "Prix unitaire moyen d'un article.", _str("nom_article", "Nom de l'article"), ["nom_article"]),

    # --- EQUIPES ---
    _tool("get_composition_equipe", "Chef et membres d'une équipe.", _str("nom_equipe", "Nom de l'équipe"), ["nom_equipe"]),
    _tool("get_equipe_par_chef", "Équipe dirigée par une personne.", _str("nom_chef", "Nom du chef"), ["nom_chef"]),
    _tool("trouver_equipe_de_membre", "Équipe d'un membre.", _str("nom_membre", "Nom du membre"), ["nom_membre"]),
    _tool("creer_equipe", "Crée une nouvelle équipe. Les membres et le chef doivent exister dans le personnel.",
          {**_str("nom_equipe", "Nom de l'équipe"),
           **_str("nom_chef", "Nom ou prénom du chef d'équipe (optionnel)"),
           **_str("noms_membres", "Noms des membres séparés par des virgules (optionnel)"),
           **_str("couleur", "Code couleur hex de l'équipe (ex: '#FF5733', optionnel)")},
          ["nom_equipe"]),
    _tool("modifier_equipe", "Modifie une équipe (nom, chef, membres, couleur).",
          {**_str("nom_equipe", "Nom actuel de l'équipe"),
           **_str("nouveau_nom", "Nouveau nom (optionnel)"),
           **_str("nom_chef", "Nouveau chef (optionnel)"),
           **_str("ajouter_membres", "Membres à ajouter, séparés par des virgules (optionnel)"),
           **_str("retirer_membres", "Membres à retirer, séparés par des virgules (optionnel)"),
           **_str("couleur", "Nouveau code couleur hex (optionnel)")},
          ["nom_equipe"]),
    _tool("supprimer_equipe", "Supprime une équipe.", _str("nom_equipe", "Nom de l'équipe"), ["nom_equipe"]),

    # --- PRESTATIONS EDC ---
    _tool("get_prestations_etude", "Prestations d'une étude de coût.", _str("nom_etude", "Nom de l'étude"), ["nom_etude"]),
    _tool("get_prestations_avec_prix_specifique", "Prestations avec prix override."),
    _tool("get_volume_prestation_totale", "Volume total d'une prestation.", _str("nom_presta", "Nom de la prestation"), ["nom_presta"]),
    _tool("ajouter_prestation", "Ajouter une nouvelle prestation au catalogue. Le prix se configure ensuite via les composantes (personnel, matériel, fournitures).",
          {**_str("new_prestation", "Nom de la prestation (ex: 'Pose de parquet')"),
           **_str("new_unite", "Unité de mesure (ex: 'm2', 'ml', 'forfait')"),
           **_num("new_quantite", "Quantité initiale ou volume associé")},
          ["new_prestation", "new_unite", "new_quantite"]),
    _tool("delete_prestation", "Archiver (supprimer) une prestation du catalogue par son nom.",
          _str("denomination", "Nom exact de la prestation à archiver"),
          ["denomination"]),

    # --- ETUDES DE COUT ---
    _tool("get_etudes_actives", "Études de coût actives."),
    _tool("get_etude_par_client", "Études d'un client.", _str("nom_client", "Nom du client"), ["nom_client"]),
    _tool("get_etudes_obsoletes", "Études actives de plus de X jours.", _num("jours_max", "Nombre de jours (défaut 90)")),
    _tool("creer_etude_de_cout",
          "Crée une nouvelle étude de coût (EDC) vide. À utiliser quand l'utilisateur demande explicitement de créer une étude de coût, une étude ou une EDC — NE PAS confondre avec 'creer_chantier'.",
          {**_str("denomination", "Nom / dénomination de l'étude de coût"),
           **_str("client", "Nom du client (optionnel)"),
           **_str("description", "Description (optionnel)"),
           **_str("adresse", "Adresse (optionnel)")},
          ["denomination"]),
    _tool("modifier_ligne_etude",
          "Modifie la quantité, le prix unitaire HT forcé et/ou le taux de TVA d'une prestation dans une étude de coût (gestionnaire uniquement). Au moins un des champs 'quantite', 'prix_override' ou 'tva' doit être fourni.",
          {**_str("nom_etude", "Nom de l'étude de coût"),
           **_str("nom_prestation", "Nom de la prestation à modifier dans l'étude"),
           **_num("quantite", "Nouvelle quantité (entier ≥ 1, optionnel)"),
           **_str("prix_override", "Nouveau prix unitaire HT forcé en euros (optionnel). Passer 'reset' ou '0' pour retirer l'override et revenir au tarif standard."),
           **_str("tva", "Nouveau taux de TVA de la ligne en pourcentage (ex: '20', '10', '5.5'). Passer 'reset' pour retirer la TVA spécifique (optionnel).")},
          ["nom_etude", "nom_prestation"]),
    _tool("modifier_infos_etude",
          "Modifie les informations générales d'une étude de coût (gestionnaire uniquement) : client rattaché, dénomination, description, adresse. Seuls les champs fournis sont mis à jour. Utiliser notamment pour rattacher ou changer le client d'une étude existante.",
          {**_str("nom_etude", "Nom de l'étude de coût à modifier"),
           **_str("nouveau_client", "Nom du nouveau client à rattacher à l'étude (optionnel). Passer 'reset' pour détacher le client."),
           **_str("nouvelle_denomination", "Nouveau nom / dénomination de l'étude (optionnel)"),
           **_str("description", "Nouvelle description (optionnel)"),
           **_str("adresse", "Nouvelle adresse (optionnel)")},
          ["nom_etude"]),
    _tool("ajouter_prestation_a_etude",
          "Ajoute une prestation existante du catalogue comme nouvelle ligne dans une étude de coût existante (gestionnaire uniquement). La quantité par défaut est 1. Utiliser quand l'utilisateur demande d'ajouter une prestation à une étude (ex: 'ajoute la prestation Tonte à l'étude Dupont'). Ne JAMAIS confondre avec 'ajouter_prestation' qui crée une nouvelle prestation dans le catalogue global.",
          {**_str("nom_etude", "Nom de l'étude de coût cible"),
           **_str("nom_prestation", "Nom de la prestation du catalogue à ajouter"),
           **_num("quantite", "Quantité (entier ≥ 1, défaut 1)")},
          ["nom_etude", "nom_prestation"]),
    _tool("supprimer_etude_de_cout",
          "Recherche une étude de coût pour suppression (archivage) et demande confirmation à l'utilisateur (gestionnaire uniquement). Ne supprime PAS directement. À utiliser dès que l'utilisateur demande de supprimer/archiver une étude, une EDC ou une étude de coût — NE JAMAIS appeler 'supprimer_client' dans ce cas.",
          _str("nom_etude", "Nom de l'étude de coût à supprimer"),
          ["nom_etude"]),
    _tool("confirmer_suppression_etude_de_cout",
          "Exécute l'archivage de l'étude de coût après confirmation explicite de l'utilisateur. Appeler UNIQUEMENT quand l'utilisateur a confirmé.",
          {"confirmation": {"type": "string", "enum": ["oui", "non"], "description": "Réponse de l'utilisateur : 'oui' pour confirmer, 'non' pour annuler"}},
          ["confirmation"]),
    _tool("generer_devis_depuis_etude",
          "Récupère ou crée le devis lié à une étude de coût, puis demande confirmation pour le télécharger. À appeler après une modification d'étude, ou quand l'utilisateur demande de générer/régénérer un devis à partir d'une étude. Le téléchargement effectif se fait ensuite via 'confirmer_telechargement'.",
          _str("nom_etude", "Nom de l'étude de coût"),
          ["nom_etude"]),

    # --- FACTURES ---
    _tool("get_factures_en_retard", "Factures impayées en retard (avec montants HT et TTC)."),
    _tool("get_bilan_financier", "Total HT par statut de facture."),
    _tool("get_factures_client",
          "Factures d'un client (brouillons inclus, avec montants HT et TTC). "
          "`statut` optionnel pour filtrer (brouillon, emise, payee, annulee, tous).",
          {**_str("nom_client", "Nom du client"),
           **_str("statut", "Filtre statut : brouillon, emise, payee, annulee, ou tous (défaut : tous)")},
          ["nom_client"]),
    _tool("get_factures_par_statut",
          "Liste TOUTES les factures de la société dans un statut donné, avec montants HT et TTC. "
          "À utiliser pour énumérer les factures en BROUILLON (non émises) — "
          "elles n'ont pas de numéro séquentiel mais leurs montants sont calculés à la volée depuis les lignes.",
          {"statut": {"type": "string", "enum": ["brouillon", "emise", "payee", "annulee"],
                      "description": "Statut à filtrer"}},
          ["statut"]),
    _tool("get_tva_a_prevoir", "TVA collectée sur factures émises/payées."),
    _tool("get_liste_avoirs", "Liste des avoirs émis."),
    _tool("verifier_facturation_etude", "Vérifie si une étude a une facture (avec montants HT et TTC).", _str("nom_etude", "Nom de l'étude"), ["nom_etude"]),

    # --- FOURNITURES ---
    _tool("get_prix_fourniture", "Prix d'une fourniture.", _str("nom_article", "Nom de l'article"), ["nom_article"]),
    _tool("calculer_cout_fournitures", "Coût total pour une quantité.",
          {**_str("nom_article", "Nom de l'article"), **_num("quantite", "Quantité")}, ["nom_article", "quantite"]),
    _tool("chercher_fourniture_par_usage", "Cherche une fourniture.", _str("mot_cle", "Mot-clé"), ["mot_cle"]),
    _tool("get_depenses_fournitures_chantier", "Fournitures achetées pour un chantier.", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("get_achats_par_fournisseur", "Achats chez un fournisseur.", _str("nom_fournisseur", "Nom du fournisseur"), ["nom_fournisseur"]),
    _tool("get_achats_recents", "Fournitures saisies récemment.", _num("nb_jours", "Nombre de jours (défaut 7)")),

    # --- FRAIS DE DEPLACEMENT ---
    _tool("calculer_forfait_deplacement", "Coût déplacement pour une zone.",
          {**_str("nom_zone", "Nom de la zone"), **_num("nb_jours", "Nombre de jours"), **_num("nb_personnes", "Nombre de personnes")},
          ["nom_zone", "nb_jours"]),
    _tool("get_info_panier_repas", "Montant panier repas d'une zone.", _str("nom_zone", "Nom de la zone"), ["nom_zone"]),
    _tool("get_zones_deplacement_triees", "Toutes les zones triées par coût."),

    # --- MATERIEL ---
    _tool("calculer_cout_materiel", "Coût d'utilisation d'une machine.",
          {**_str("nom_machine", "Nom de la machine"), **_num("nb_heures", "Nombre d'heures")}, ["nom_machine", "nb_heures"]),
    _tool("get_catalogue_materiel", "Liste du parc matériel."),
    _tool("comparer_prix_materiel", "Compare taux interne vs externe.",
          {**_str("nom_machine", "Nom de la machine"), **_num("prix_externe", "Prix externe (€/h)")}, ["nom_machine", "prix_externe"]),
    _tool("get_utilisation_materiel_chantier", "Matériel utilisé sur un chantier.", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("get_materiel_par_date", "Matériel utilisé à une date.", _str("date_recherche", "Date (DD/MM/YYYY)"), ["date_recherche"]),
    _tool("get_frequence_utilisation", "Fréquence d'utilisation d'une machine.", _str("nom_machine", "Nom de la machine"), ["nom_machine"]),

    # --- MATIERES PREMIERES ---
    _tool("get_alerte_stock_matieres", "Matières premières en stock faible.", _num("seuil_alerte", "Seuil d'alerte")),
    _tool("get_valeur_stock_total", "Valeur totale du stock."),
    _tool("get_consommation_matiere", "Consommation d'une matière première.", _str("nom_matiere", "Nom de la matière"), ["nom_matiere"]),

    # --- NOTES ---
    _tool("get_notes_chantier", "Notes d'un chantier.", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("get_notes_confidentielles", "Notes confidentielles (gestionnaires)."),
    _tool("chercher_dans_notes", "Cherche dans les notes.", _str("mot_cle", "Mot-clé"), ["mot_cle"]),
    _tool("ajouter_note_technique",
          "Ajoute une note technique à un chantier. Si l'utilisateur a uploadé "
          "des photos via le bouton + de la zone de saisie, elles sont "
          "AUTOMATIQUEMENT attachées à la note créée — tu n'as PAS besoin de "
          "passer les photos en argument, ni d'appeler un autre outil.",
          {**_str("nom_chantier", "Nom du chantier"), **_str("message", "Contenu de la note"),
           "secret": {"type": "boolean", "description": "Note confidentielle (true) ou publique (false)"}},
          ["nom_chantier", "message"]),
    _tool("attacher_photos_a_note_existante",
          "Attache les photos en attente (uploadées via le bouton + du chatbot) "
          "à une note déjà existante identifiée par son ID. À utiliser quand "
          "l'utilisateur veut compléter une note précise plutôt que d'en créer "
          "une nouvelle. Pour créer une nouvelle note avec photos, utiliser "
          "plutôt 'ajouter_note_technique' (les photos sont attachées automatiquement).",
          _num("id_note", "ID de la note à compléter"),
          ["id_note"]),
    _tool("modifier_note", "Modifie le contenu d'une note existante par son ID.",
          {**_num("id_note", "ID de la note"), **_str("nouveau_message", "Nouveau contenu")},
          ["id_note", "nouveau_message"]),
    _tool("supprimer_note", "Supprime une note par son ID.",
          _num("id_note", "ID de la note"), ["id_note"]),

    # --- PERSONNEL ---
    _tool("calculer_cout_salarial", "Coût d'un employé.",
          {**_str("nom_employe", "Nom de l'employé"), **_num("nb_heures", "Nombre d'heures")}, ["nom_employe", "nb_heures"]),
    _tool("get_liste_personnel", "Liste complète du personnel avec rôle, taux horaire et statut."),
    _tool("get_personnel_par_poste", "Employés par poste.", _str("intitule_poste", "Intitulé du poste"), ["intitule_poste"]),
    _tool("get_statistiques_salaires", "Statistiques taux horaires."),
    _tool("creer_personnel", "Crée un nouveau membre du personnel (gestionnaire uniquement). L'email est obligatoire : un lien d'activation lui est envoyé pour qu'il choisisse lui-même son mot de passe. Aucun mot de passe n'est généré ni transmis dans la conversation.",
          {**_str("nom", "Nom de famille"),
           **_str("prenom", "Prénom"),
           "role": {"type": "string", "enum": ["gestionnaire", "conducteur", "chef", "ouvrier"], "description": "Rôle (défaut: ouvrier)"},
           **_str("telephone", "Numéro de téléphone (optionnel)"),
           **_str("email", "Adresse email (obligatoire, sert à envoyer le lien d'activation)"),
           **_str("taux_horaire_ht", "Taux horaire HT en euros (optionnel, sinon taux du rôle)")},
          ["nom", "prenom", "email"]),
    _tool("modifier_personnel", "Modifie un membre du personnel existant (gestionnaire uniquement). Seuls les champs fournis sont mis à jour.",
          {**_str("nom_ou_prenom", "Nom, prénom ou username du membre à modifier"),
           **_str("nouveau_nom", "Nouveau nom de famille (optionnel)"),
           **_str("nouveau_prenom", "Nouveau prénom (optionnel)"),
           **_str("telephone", "Nouveau téléphone (optionnel)"),
           **_str("email", "Nouvelle adresse email (optionnel)"),
           "role": {"type": "string", "enum": ["gestionnaire", "conducteur", "chef", "ouvrier"], "description": "Nouveau rôle (optionnel)"},
           **_str("taux_horaire_ht", "Nouveau taux horaire HT en euros (optionnel)"),
           **_str("actif", "Statut : 'oui' ou 'non' (optionnel)")},
          ["nom_ou_prenom"]),
    _tool("supprimer_personnel", "Recherche un membre du personnel pour suppression et demande confirmation à l'utilisateur (gestionnaire uniquement). Ne supprime PAS directement.",
          _str("nom_ou_prenom", "Nom, prénom ou username du membre à supprimer"),
          ["nom_ou_prenom"]),
    _tool("confirmer_suppression_personnel", "Exécute la suppression du personnel après confirmation explicite de l'utilisateur. Appeler UNIQUEMENT quand l'utilisateur a confirmé.",
          {"confirmation": {"type": "string", "enum": ["desactiver", "supprimer", "annuler"], "description": "'desactiver' pour retirer des listes (historique conservé), 'supprimer' pour suppression définitive, 'annuler' pour annuler"}},
          ["confirmation"]),

    # --- PLANNING MATERIEL ---
    _tool("get_planning_engin", "Planning d'un engin.",
          {**_str("nom_engin", "Nom de l'engin"), **_str("date_specifique", "Date (DD/MM/YYYY)")}, ["nom_engin"]),
    _tool("verifier_conflits_planning", "Conflits de planning matériel."),
    _tool("get_mouvements_materiel", "Engins mobilisés un jour.", _str("date_j", "Date (DD/MM/YYYY)"), ["date_j"]),

    # --- PLANNING PERSONNEL ---
    _tool("get_agenda_personne", "Planning d'un employé.",
          {**_str("nom_personne", "Nom de la personne"), **_str("date_specifique", "Date (DD/MM/YYYY)")}, ["nom_personne"]),
    _tool("get_equipe_sur_chantier", "Équipe sur un chantier à un moment.",
          {**_str("nom_chantier", "Nom du chantier"), **_str("date_j", "Date (DD/MM/YYYY)"), **_str("periode", "Période (matin/apres_midi)")},
          ["nom_chantier", "date_j", "periode"]),
    _tool("verifier_conflits_personnel", "Conflits de planning personnel."),
    _tool("affecter_personnel_planning", "Affecte un employé sur un chantier dans le planning à une date et période donnée.",
          {**_str("nom_personne", "Nom ou prénom de l'employé"),
           **_str("nom_chantier", "Nom du chantier"),
           **_str("date_j", "Date (DD/MM/YYYY)"),
           "periode": {"type": "string", "enum": ["matin", "apres_midi", "journee"], "description": "Période (défaut: journee)"},
           **_str("note", "Note optionnelle")},
          ["nom_personne", "nom_chantier", "date_j"]),

    # --- PRESTATIONS (global) ---
    _tool("get_cout_revient_prestation", "Coût de revient d'une prestation.", _str("nom_prestation", "Nom de la prestation"), ["nom_prestation"]),
    _tool("verifier_besoin_humain_prestation", "Besoin en personnel d'une prestation.", _str("nom_prestation", "Nom de la prestation"), ["nom_prestation"]),
    _tool("get_prestations_par_unite", "Prestations par unité.", _str("unite_recherchee", "Unité (m2, heure, etc.)"), ["unite_recherchee"]),
    _tool("get_prestations_incompletes", "Prestations sans ressources."),
    _tool("lister_prestations", "Liste toutes les prestations avec leurs prix (coût HT, marge, PV HT, TTC)."),

    # --- PRIX ---
    _tool("get_prix_ttc_article", "Prix TTC d'un article.", _str("nom_article", "Nom de l'article"), ["nom_article"]),
    _tool("get_articles_par_tva", "Articles par taux de TVA.", _num("taux", "Taux TVA (ex: 0.10, 0.20)"), ["taux"]),
    _tool("estimer_cout_volume", "Coût total pour une quantité.",
          {**_str("nom_article", "Nom de l'article"), **_num("quantite", "Quantité")}, ["nom_article", "quantite"]),

    # --- MAIN D'OEUVRE ---
    _tool("get_tarif_facturation_role", "Tarif de facturation d'un rôle.",
          {**_str("nom_role", "Nom du rôle"), **_num("nb_heures", "Nombre d'heures")}, ["nom_role"]),
    _tool("get_marge_horaire_role", "Marge horaire d'un employé.", _str("nom_employe", "Nom de l'employé"), ["nom_employe"]),
    _tool("verifier_anomalies_tarifs", "Rôles actifs avec tarif à 0."),

    # --- SAISIE HEURES ---
    _tool("get_total_paniers_repas", "Nombre de paniers repas.",
          {**_str("nom_personnel", "Nom (optionnel)"), **_str("mois", "Mois (01-12)")}),
    _tool("get_cout_humain_chantier", "Coût des heures sur un chantier.", _str("nom_chantier", "Nom du chantier"), ["nom_chantier"]),
    _tool("verifier_anomalies_saisie_heures", "Incohérences dans les saisies d'heures."),

    # --- TACHES ---
    _tool("get_taches_par_utilisateur", "Tâches d'une personne.", _str("nom_utilisateur", "Nom"), ["nom_utilisateur"]),
    _tool("get_taches_non_assignees", "Tâches sans responsable."),
    _tool("chercher_tache", "Recherche de tâche.", _str("mot_cle", "Mot-clé"), ["mot_cle"]),

    # --- TAXES ---
    _tool("get_valeur_taxe", "Valeur d'une taxe.", _str("nom_taxe", "Nom de la taxe"), ["nom_taxe"]),
    _tool("ventiler_montant_ttc", "Décompose TTC en HT + TVA.",
          {**_num("montant_ttc", "Montant TTC"), **_str("nom_taxe", "Nom de la taxe")}, ["montant_ttc"]),
    _tool("suggerer_taxe_par_activite", "Suggère la TVA selon les travaux.", _str("description_travaux", "Description des travaux"), ["description_travaux"]),

    # --- TRESORERIE ---
    _tool("get_solde_facture", "Solde d'une facture.", _str("id_facture", "Numéro ou ID"), ["id_facture"]),
    _tool("get_encaissements_par_periode", "Paiements reçus sur une période.",
          {**_str("mois", "Mois (01-12)"), **_str("annee", "Année")}, ["mois", "annee"]),

    # --- RH ---
    _tool("get_alertes_contrats", "Contrats CDD à surveiller.", _num("jours_prev", "Jours de prévision")),
    _tool("get_contact_urgence_employe", "Infos de contact d'un employé.", _str("nom_employe", "Nom de l'employé"), ["nom_employe"]),

    # --- CATÉGORIES D'ÉTUDE DE COÛT ---
    _tool("lister_categories_edc", "Liste toutes les catégories d'étude de coût."),
    _tool("modifier_categorie_edc", "Modifie le nom ou l'ordre d'une catégorie d'étude de coût.",
          {**_str("nom_actuel", "Nom actuel de la catégorie"),
           **_str("nouveau_nom", "Nouveau nom (optionnel)"),
           **_num("ordre", "Nouvel ordre d'affichage (optionnel)")},
          ["nom_actuel"]),
    _tool("supprimer_categorie_edc", "Supprime une catégorie d'étude de coût.", _str("nom_categorie", "Nom de la catégorie"), ["nom_categorie"]),

    # --- UNITÉS DE MESURE ---
    _tool("lister_unites", "Liste toutes les unités de mesure disponibles (globales et privées)."),
    _tool("creer_unite",
          "Crée une nouvelle unité de mesure privée pour la société (paramètres → unités). "
          "À utiliser dès que l'utilisateur demande d'ajouter/créer une unité (ex : 'inches', 'palette'). "
          "NE PAS utiliser ajouter_prestation pour créer une unité.",
          {**_str("label", "Label de l'unité (ex : 'inches', 'palette', 'sac')"),
           **_str("category", "Catégorie : longueur, surface, volume, masse, pièce, temps, autre (optionnel)")},
          ["label"]),
    _tool("modifier_unite", "Modifie le label ou la catégorie d'une unité de mesure privée.",
          {**_str("label_actuel", "Label actuel de l'unité"),
           **_str("nouveau_label", "Nouveau label (optionnel)"),
           **_str("category", "Nouvelle catégorie : longueur, surface, volume, masse, pièce, temps, autre (optionnel)")},
          ["label_actuel"]),
    _tool("supprimer_unite", "Supprime une unité de mesure privée.", _str("label_unite", "Label de l'unité"), ["label_unite"]),

    # --- RECHERCHE DOCUMENTAIRE (RAG) ---
    _tool(
        "rechercher_dans_documents",
        "Recherche dans les fichiers indexés (devis, factures émises et avoirs, études de coût, contrats, ou tout document — PDF, Excel, Word, CSV — uploadé par l'utilisateur). À appeler dès que la question porte sur le contenu d'un fichier — y compris résumé, contenu général, montants, lignes, descriptions, clauses, ou extraction de détail. Ne pas répondre 'je n'ai pas accès au fichier' : si un document est mentionné dans le contexte, il est indexé et interrogeable via cette fonction.",
        {**_str("question", "La question ou requête à poser aux documents (peut être un résumé global ou un détail précis)"),
         **_num("devis_id", "ID optionnel d'un devis spécifique à interroger. À omettre pour interroger les fichiers uploadés."),
         **_num("facture_id", "ID optionnel d'une facture (ou avoir) spécifique à interroger pour cibler son contenu chiffré. Ne renseigner que si l'ID numérique est connu (issu d'un appel précédent). Sinon, citer le numéro FA-/AV- dans `nom_document` — l'orchestrateur résoudra l'ID."),
         **_str("nom_document", "Nom (ou portion du nom) du document à cibler. Accepte aussi un numéro de facture (FA-AAAA-NNNN) ou d'avoir (AV-AAAA-NNNN), ou un nom de client pour scoper sur toutes les factures de ce client. À renseigner pour scoper la recherche. À omettre pour chercher largement.")},
        ["question"],
    ),

    # --- DOCUMENTS UPLOADÉS (Mes documents) ---
    _tool(
        "supprimer_document",
        "Recherche un document PDF uploadé dans « Mes documents » par son nom et demande confirmation à l'utilisateur. Ne supprime PAS directement. À utiliser quand l'utilisateur demande de supprimer/retirer un document, un PDF ou un fichier qu'il a uploadé via le chatbot.",
        _str("nom_document", "Nom (ou portion du nom) du document à supprimer, tel qu'il apparaît dans Mes documents"),
        ["nom_document"],
    ),
    _tool(
        "confirmer_suppression_document",
        "Exécute la suppression du document après confirmation explicite de l'utilisateur. Appeler UNIQUEMENT quand l'utilisateur a confirmé vouloir supprimer.",
        {"confirmation": {"type": "string", "enum": ["oui", "non"], "description": "Réponse de l'utilisateur : 'oui' pour supprimer, 'non' pour annuler"}},
        ["confirmation"],
    ),
]


# =====================================================================
# FILTRAGE PAR RÔLE + INTENT
# =====================================================================
# OpenAI plafonne à 128 tools par appel. Deux niveaux de filtrage :
#   1. par rôle : `GESTIONNAIRE_ONLY` ∪ `FORBIDDEN_FOR[role]` sont
#      retirés pour les non-gestionnaires (ils seraient de toute façon
#      refusés à l'exécution par le garde-fou de l'orchestrateur).
#   2. par intent : si `intent_categories` ou `force_categories` est
#      fourni, seuls les tools de ces catégories (+ ALWAYS_INCLUDED)
#      sont exposés. Cela permet de dépasser le plafond de 128 tools en
#      n'en exposant que ~30-60 par appel.

# Plafond dur OpenAI : si la liste retournée dépasse cette taille, l'API
# rejette l'appel. Sert de filet de sécurité pour le mode bypass (tous
# les tools exposés au gestionnaire) — au-delà, on tronque en gardant en
# priorité ALWAYS_INCLUDED.
MAX_TOOLS_PER_CALL = 128


def get_tools_for_user(user, intent_categories=None, force_categories=None):
    """Retourne la liste des tool schemas exposés à un utilisateur donné.

    Args:
        user: utilisateur Django (seul `user.role` est lu).
        intent_categories: liste de catégories choisies par le router.
        force_categories: catégories à inclure systématiquement (ex: flux
            multi-tour de confirmation déjà entamés).

    Si `intent_categories` ET `force_categories` sont None, renvoie la
    liste complète (filtrée uniquement par rôle) — comportement legacy.
    """
    forbidden = forbidden_for_role(getattr(user, "role", ""))
    role_filtered = [t for t in TOOLS if t["function"]["name"] not in forbidden]

    if intent_categories is None and force_categories is None:
        result = role_filtered
    else:
        allowed_cats = set(intent_categories or []) | set(force_categories or [])
        allowed_names = set(ALWAYS_INCLUDED) | {
            n for cat in allowed_cats for n in TOOL_CATEGORIES.get(cat, ())
        }
        result = [t for t in role_filtered if t["function"]["name"] in allowed_names]

    # Filet de sécurité : si on dépasse 128 (cas du gestionnaire en mode
    # bypass après ajout de nouveaux tools), on tronque en préservant
    # ALWAYS_INCLUDED. Les tools sacrifiés sont les derniers déclarés
    # dans TOOLS hors ALWAYS_INCLUDED.
    if len(result) > MAX_TOOLS_PER_CALL:
        always = [t for t in result if t["function"]["name"] in ALWAYS_INCLUDED]
        autres = [t for t in result if t["function"]["name"] not in ALWAYS_INCLUDED]
        budget = MAX_TOOLS_PER_CALL - len(always)
        result = always + autres[:budget]

    return result
