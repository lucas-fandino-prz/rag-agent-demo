# core/services/chat_history.py
# ============================================================
# Persistance de l'historique du chatbot en base (modèle ChatMessage).
#
# Remplace `request.session["chatbot_historique"]` : la conversation
# survit aux changements de navigateur et à l'expiration de session.
#
# Format manipulé = exactement celui attendu par l'API OpenAI
#   {"role": "system" | "user" | "assistant" | "tool",
#    "content": str | None,
#    "tool_call_id": str (uniquement role="tool"),
#    "tool_calls": [...] (uniquement role="assistant")}
#
# Le message `system` est volontairement NON persisté : il est régénéré
# à chaque load par `_build_initial_historique` pour rester à jour (date
# du jour, description du rôle utilisateur).
# ============================================================

import logging

from django.db import transaction

from core.models import ChatMessage
from core.services.chatbot_orchestrator import _build_initial_historique


logger = logging.getLogger(__name__)


def load_historique(user) -> list[dict]:
    """Reconstitue l'historique OpenAI à partir de la base.

    Renvoie toujours une liste commençant par un message `system` frais
    (date du jour, rôle du user) — comme le faisait l'ancien chemin
    via `_build_initial_historique` quand la session était vide.
    """
    historique = _build_initial_historique(user)

    qs = ChatMessage.objects.filter(user=user).order_by("id")
    for msg in qs:
        entry = {"role": msg.role}
        # OpenAI accepte content=None uniquement pour un assistant qui
        # ne porte que des tool_calls. Pour tous les autres cas, on
        # renvoie la chaîne stockée (potentiellement vide).
        if msg.role == "assistant" and msg.tool_calls and not msg.content:
            entry["content"] = None
        else:
            entry["content"] = msg.content or ""
        if msg.role == "tool" and msg.tool_call_id:
            entry["tool_call_id"] = msg.tool_call_id
        if msg.role == "assistant" and msg.tool_calls:
            entry["tool_calls"] = msg.tool_calls
        historique.append(entry)

    return historique


@transaction.atomic
def save_historique(user, societe, historique: list[dict]) -> None:
    """Synchronise la base avec la liste en mémoire.

    Stratégie : delete-all + bulk_create. Le volume reste borné par
    `_trim_historique` (≤ ~40 messages) → ~40 INSERTs par tour, négligeable.
    Atomique pour éviter de laisser une moitié d'historique en base si
    le serveur plante en plein milieu.

    Le message `system` (`historique[0]`) n'est jamais persisté.
    """
    if not historique:
        ChatMessage.objects.filter(user=user).delete()
        return

    ChatMessage.objects.filter(user=user).delete()

    objs = []
    for entry in historique:
        role = entry.get("role")
        if role not in ("user", "assistant", "tool"):
            # Skip system (régénéré dynamiquement) et tout rôle inconnu.
            continue
        objs.append(
            ChatMessage(
                user=user,
                societe=societe,
                role=role,
                content=entry.get("content"),
                tool_call_id=entry.get("tool_call_id") or "",
                tool_calls=entry.get("tool_calls"),
            )
        )

    if objs:
        ChatMessage.objects.bulk_create(objs)


def clear_historique(user) -> None:
    """Supprime tous les messages du user (équivalent du reset session)."""
    ChatMessage.objects.filter(user=user).delete()
