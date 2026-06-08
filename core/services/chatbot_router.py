# core/services/chatbot_router.py
# ============================================================
# Router d'intent : choisit 1-3 catégories de tools pertinentes
# pour le message utilisateur. Permet de contourner la limite
# OpenAI de 128 tools en n'exposant qu'un sous-ensemble par appel.
#
# Stratégie : un appel `gpt-4o-mini` court, avec response_format
# JSON. Cache LRU sur la version normalisée du message pour éviter
# de re-router des phrases identiques. Fallback safe (toutes
# catégories) si l'appel échoue.
# ============================================================

import json
import logging
from functools import lru_cache

from openai import OpenAI

from core.services.chatbot_tools import TOOL_CATEGORIES

logger = logging.getLogger(__name__)

_CATEGORIES = list(TOOL_CATEGORIES.keys())

ROUTER_SYSTEM = (
    "Tu es un routeur d'intent pour une app de gestion paysagiste. "
    "À partir du message utilisateur, sélectionne 1 à 3 catégories de "
    "fonctions pertinentes parmi cette liste exacte : "
    f"{_CATEGORIES}. "
    "Réponds UNIQUEMENT par un JSON de la forme "
    '{"categories": ["cat1", "cat2"]}. '
    "Aucun texte hors JSON. Si le message est vague ou conversationnel "
    "(salutation, remerciement), renvoie une liste vide."
)


@lru_cache(maxsize=512)
def _route_cached(message_norm: str) -> tuple:
    """Appel OpenAI mis en cache. Renvoie un tuple (hashable) de catégories."""
    try:
        client = OpenAI()
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            max_tokens=60,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": ROUTER_SYSTEM},
                {"role": "user", "content": message_norm},
            ],
        )
        data = json.loads(resp.choices[0].message.content or "{}")
        cats = [c for c in data.get("categories", []) if c in TOOL_CATEGORIES]
        if not cats:
            # Message conversationnel : on renvoie quand même tout pour ne pas
            # bloquer le LLM si jamais il a besoin d'une fonction.
            return tuple(_CATEGORIES)
        return tuple(cats[:3])
    except Exception as e:
        logger.warning("Router intent KO, fallback all categories: %s", e)
        return tuple(_CATEGORIES)


def route_intent(message: str) -> list[str]:
    """Renvoie la liste des catégories de tools à exposer pour ce message."""
    if not message:
        return list(_CATEGORIES)
    # Normalisation pour maximiser les hits de cache
    norm = message.strip().lower()[:300]
    return list(_route_cached(norm))
