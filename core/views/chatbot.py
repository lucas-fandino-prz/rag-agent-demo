# core/views/chatbot.py
# ============================================================
# Vues HTTP du chatbot.
#
# Toute la logique métier (tool-calling, prompt système, schémas)
# vit dans core/services/chatbot_*.py — cette vue n'est qu'une
# fine couche HTTP qui parse la requête, délègue à l'orchestrateur,
# et formate la réponse JSON.
# ============================================================

import json
import logging
import mimetypes
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from django.apps import apps
from django.conf import settings
from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.http import FileResponse, Http404, JsonResponse, StreamingHttpResponse
from django.shortcuts import redirect, render
from django.views.decorators.http import require_POST

from openai import APIStatusError

from core.services.chatbot_orchestrator import process_message, stream_tokens
from core.services.chat_history import (
    load_historique,
    save_historique,
    clear_historique,
)
# Re-export pour préserver l'import existant `from core.views.chatbot import transcribe_audio`
from core.services.chatbot_stt import transcribe_audio  # noqa: F401


logger = logging.getLogger(__name__)


@login_required
def chatbot_page(request):
    return render(request, "core/chatbot.html")


_FILE_TYPE_ICONS = {
    "pdf":  ("bi-file-earmark-pdf",         "#e74c3c"),
    "docx": ("bi-file-earmark-word",        "#2b579a"),
    "xlsx": ("bi-file-earmark-excel",       "#217346"),
    "csv":  ("bi-file-earmark-spreadsheet", "#217346"),
    "txt":  ("bi-file-earmark-text",        "#6c757d"),
    "md":   ("bi-file-earmark-text",        "#6c757d"),
}

# Formats que le navigateur sait afficher inline. Les autres (docx, xlsx…)
# déclencheraient un download au clic sur « Visualiser » → on barre le bouton.
_PREVIEWABLE_EXTENSIONS = {"pdf", "txt", "md", "csv"}


def _enrichir_doc_icone(doc):
    ext = Path(doc.get("nom", "")).suffix.lower().lstrip(".")
    icon, color = _FILE_TYPE_ICONS.get(ext, ("bi-file-earmark", "#6c757d"))
    return {
        **doc,
        "icon": icon,
        "icon_color": color,
        "previewable": ext in _PREVIEWABLE_EXTENSIONS,
    }


def _document_storage_path(societe_id: int, document_id: str, suffix: str) -> Path:
    """Chemin disque où sont conservés les fichiers RAG bruts (pour preview)."""
    safe_suffix = suffix.lower() if suffix.startswith(".") else f".{suffix.lower()}"
    return Path(settings.MEDIA_ROOT) / "rag_documents" / str(societe_id) / f"{document_id}{safe_suffix}"


def _heal_file_path(doc, societe_id):
    """
    Si l'entrée n'a pas de `file_path` mais que le fichier est présent sur
    disque au chemin déterministe (cas des docs indexés avant l'ajout du
    champ, ou avant un crash du `os.replace`), on récupère le chemin relatif.
    Retourne (entry_modifiée, has_changed).
    """
    file_rel = doc.get("file_path")
    media_root = Path(settings.MEDIA_ROOT).resolve()

    if file_rel:
        # Vérifie que le fichier existe encore (utilisateur peut avoir purgé media/)
        candidate = (media_root / file_rel).resolve()
        if str(candidate).startswith(str(media_root)) and candidate.exists():
            return doc, False
        # Fichier référencé mais absent → on dropera la valeur ci-dessous
        file_rel = None

    document_id = doc.get("document_id")
    suffix = Path(doc.get("nom") or "").suffix
    if document_id and suffix and societe_id:
        candidate = _document_storage_path(societe_id, document_id, suffix).resolve()
        if str(candidate).startswith(str(media_root)) and candidate.exists():
            healed = {**doc, "file_path": str(candidate.relative_to(media_root))}
            return healed, True

    if doc.get("file_path") and not file_rel:
        # On a effacé un file_path obsolète, on persiste le nettoyage.
        return {**doc, "file_path": None}, True
    return doc, False


@login_required
def documents_list(request):
    """
    Liste des documents uploadés via le chatbot et indexés dans le RAG.
    Pour l'instant, lecture depuis la session (rag_document_ids) — pas de persistance DB.
    """
    raw_documents = request.session.get("rag_document_ids") or []
    societe = getattr(request.user, "entreprise", None)
    societe_id = getattr(societe, "id", None)

    healed_documents = []
    session_changed = False
    for doc in raw_documents:
        if not isinstance(doc, dict):
            healed_documents.append(doc)
            continue
        new_doc, changed = _heal_file_path(doc, societe_id)
        if changed:
            session_changed = True
        healed_documents.append(new_doc)

    if session_changed:
        request.session["rag_document_ids"] = healed_documents
        request.session.modified = True

    documents = [_enrichir_doc_icone(d) for d in healed_documents if isinstance(d, dict)]
    return render(request, "core/documents_list.html", {"documents": documents})


@login_required
@require_POST
def documents_delete(request, document_id):
    """
    Supprime un document indexé : retire les vecteurs de ChromaDB et
    l'entrée correspondante de la session utilisateur.
    """
    documents = request.session.get("rag_document_ids") or []
    doc_entry = next(
        (d for d in documents if isinstance(d, dict) and d.get("document_id") == document_id),
        None,
    )

    if doc_entry is None:
        messages.error(request, "Document introuvable.")
        return redirect("documents_list")

    try:
        rag_service = apps.get_app_config("core").rag_service
        rag_service.vector_db.delete(where={"document_id": document_id})
    except Exception:
        logger.exception("Échec suppression vecteurs RAG (document_id=%s)", document_id)
        messages.error(request, "Échec de la suppression du document.")
        return redirect("documents_list")

    # Supprimer le fichier brut conservé pour la preview (best-effort).
    file_rel = doc_entry.get("file_path")
    if file_rel:
        try:
            file_abs = (Path(settings.MEDIA_ROOT) / file_rel).resolve()
            media_root = Path(settings.MEDIA_ROOT).resolve()
            # Garde-fou path traversal : refuse tout chemin hors de MEDIA_ROOT.
            if str(file_abs).startswith(str(media_root)) and file_abs.exists():
                file_abs.unlink()
        except OSError:
            logger.warning("Impossible de supprimer le fichier RAG %s", file_rel)

    request.session["rag_document_ids"] = [
        d for d in documents
        if not (isinstance(d, dict) and d.get("document_id") == document_id)
    ]
    session_docs = request.session.get("rag_session_documents") or []
    request.session["rag_session_documents"] = [
        d for d in session_docs
        if not (isinstance(d, dict) and d.get("document_id") == document_id)
    ]
    # Reset de la conversation : les anciens messages `tool` (en base
    # ChatMessage) contiennent les chunks RAG du doc supprimé + les
    # réponses assistant qui les citent. Sans purge, le LLM continue de
    # "voir" le document au tour suivant et hallucine (mélange de chunks
    # d'autres docs/devis). Plus simple et plus sûr que de tenter une
    # suppression ciblée des messages liés (qui casserait l'appariement
    # assistant↔tool exigé par OpenAI).
    clear_historique(request.user)
    request.session.pop("pending_suppression_document", None)
    request.session.modified = True

    messages.success(
        request,
        f"Document « {doc_entry.get('nom', '')} » supprimé.",
    )
    return redirect("documents_list")


@login_required
def documents_preview(request, document_id):
    """
    Sert le fichier brut d'un document indexé (PDF, DOCX, etc.) pour preview
    inline. Filtré par session utilisateur : seul le propriétaire du document
    (présent dans son `rag_document_ids`) peut le télécharger.
    """
    documents = request.session.get("rag_document_ids") or []
    doc_entry = next(
        (d for d in documents if isinstance(d, dict) and d.get("document_id") == document_id),
        None,
    )
    if doc_entry is None or not doc_entry.get("file_path"):
        raise Http404("Document introuvable.")

    media_root = Path(settings.MEDIA_ROOT).resolve()
    file_abs = (media_root / doc_entry["file_path"]).resolve()
    # Garde-fou path traversal : refuse tout chemin hors de MEDIA_ROOT.
    if not str(file_abs).startswith(str(media_root)) or not file_abs.exists():
        raise Http404("Fichier introuvable.")

    content_type, _ = mimetypes.guess_type(str(file_abs))
    as_attachment = request.GET.get("download") in ("1", "true", "yes")
    return FileResponse(
        open(file_abs, "rb"),
        content_type=content_type or "application/octet-stream",
        filename=doc_entry.get("nom") or file_abs.name,
        as_attachment=as_attachment,
    )


@login_required
@require_POST
def chatbot_api(request):
    try:
        body = json.loads(request.body)
        message = body.get("message", "").strip()
        if not message:
            return JsonResponse({"error": "Message vide."}, status=400)

        societe = request.user.entreprise
        historique = load_historique(request.user)

        reponse_texte, historique, download_payload = process_message(
            user=request.user,
            societe=societe,
            message=message,
            historique=historique,
            session_state=request.session,
        )

        save_historique(request.user, societe, historique)
        request.session.modified = True

        payload = {"response": reponse_texte}
        if download_payload:
            payload["download"] = download_payload
        payload["pending_photos_ids"] = [
            p.get("photo_id")
            for p in (request.session.get("pending_photos") or [])
            if isinstance(p, dict) and p.get("photo_id")
        ]
        return JsonResponse(payload)

    except APIStatusError as e:
        logger.warning("Erreur API OpenAI (status %s): %s", e.status_code, e)
        # Contexte trop long ou corrompu → reset automatique de la conversation
        if e.status_code in (400, 429):
            clear_historique(request.user)
            request.session.pop("rag_session_documents", None)
            request.session.modified = True
        return JsonResponse({
            "response": (
                "🌿 La conversation est devenue trop longue et a été "
                "réinitialisée automatiquement. Vous pouvez reposer "
                "votre question."
            ),
            "auto_reset": True,
        })

    except RuntimeError as e:
        logger.warning("Boucle chatbot interrompue : %s", e)
        return JsonResponse({"error": str(e)}, status=500)

    except Exception:
        logger.exception("Erreur chatbot")
        return JsonResponse({
            "response": (
                "Une erreur inattendue s'est produite. "
                "Veuillez réessayer ou réinitialiser la conversation."
            ),
        }, status=500)


@login_required
@require_POST
def chatbot_reset(request):
    clear_historique(request.user)
    # On ne touche pas à `rag_document_ids` (source de vérité de
    # « Mes documents », persistante). Seul l'index éphémère des PDFs
    # uploadés *dans la conversation courante* est purgé : c'est lui qui
    # déclenche le bypass du router et l'injection du rappel système.
    request.session.pop("rag_session_documents", None)
    request.session.modified = True
    return JsonResponse({"ok": True})


# =============================================================================
# Endpoint streaming (Stratégie A : pseudo-streaming)
# =============================================================================
#
# Flux :
#   1. On appelle process_message (non-streamé) pour obtenir la réponse complète.
#      → toute la boucle de tool-calling se fait ici, comme avant.
#   2. On sauve la session AVANT de retourner la StreamingHttpResponse,
#      car le session middleware ne sauve pas en cours de stream.
#   3. On retourne un générateur qui yields une ligne JSON par token,
#      avec un petit délai (cf. stream_tokens).
#
# Format de framing : NDJSON (une ligne JSON par event, séparée par \n).
# Events possibles côté client :
#   {"type": "token",  "content": "..."}        ← morceau de texte
#   {"type": "done"}                             ← fin du stream
#   {"type": "done",   "download": {...}}        ← fin + déclenchement DL PDF
#   {"type": "auto_reset", "message": "..."}     ← session reset (équiv. JSON 400/429)
#   {"type": "error",  "message": "..."}         ← erreur fatale
# =============================================================================

@login_required
@require_POST
def chatbot_api_stream(request):
    try:
        body = json.loads(request.body)
    except json.JSONDecodeError:
        return JsonResponse({"error": "Body JSON invalide."}, status=400)

    message = (body.get("message") or "").strip()
    if not message:
        return JsonResponse({"error": "Message vide."}, status=400)

    societe = request.user.entreprise
    historique = load_historique(request.user)

    # Étape 1 : appel non-streamé à l'orchestrateur (toute la boucle tool-calling).
    # Si une erreur survient ici, on n'a pas encore commencé à streamer →
    # on peut renvoyer une réponse JSON classique avec le bon status code.
    try:
        reponse_texte, historique, download_payload = process_message(
            user=request.user,
            societe=societe,
            message=message,
            historique=historique,
            session_state=request.session,
        )
    except APIStatusError as e:
        logger.warning("Erreur API OpenAI (status %s): %s", e.status_code, e)
        if e.status_code in (400, 429):
            clear_historique(request.user)
            request.session.pop("rag_session_documents", None)
            request.session.modified = True
        return JsonResponse({
            "type": "auto_reset",
            "message": (
                "🌿 La conversation est devenue trop longue et a été "
                "réinitialisée automatiquement. Vous pouvez reposer votre question."
            ),
        })
    except RuntimeError as e:
        logger.warning("Boucle chatbot interrompue : %s", e)
        return JsonResponse({"type": "error", "message": str(e)}, status=500)
    except Exception:
        logger.exception("Erreur chatbot stream")
        return JsonResponse({
            "type": "error",
            "message": "Une erreur inattendue s'est produite. Veuillez réessayer.",
        }, status=500)

    if not reponse_texte:
        return JsonResponse({
            "type": "error",
            "message": "Réponse vide du modèle.",
        }, status=500)

    # Étape 2 : persister AVANT le streaming.
    # L'historique part en base (ChatMessage). Pour la session Django on
    # ne sauve plus que les flags / docs éphémères — le SessionMiddleware
    # ne saurait pas le faire correctement avec un générateur (la
    # response reste "vivante" pendant toute la durée du stream).
    save_historique(request.user, societe, historique)
    request.session.modified = True

    # Snapshot des ids photos encore en attente (après éventuelle conso par
    # `ajouter_note_technique`). Le front s'en sert pour retirer les
    # miniatures dont les fichiers ont été attachés à une note.
    pending_photos_ids = [
        p.get("photo_id")
        for p in (request.session.get("pending_photos") or [])
        if isinstance(p, dict) and p.get("photo_id")
    ]

    # Étape 3 : générateur d'events NDJSON.
    def event_generator():
        try:
            for token in stream_tokens(reponse_texte):
                yield json.dumps({"type": "token", "content": token}) + "\n"

            payload = {"type": "done"}
            if download_payload:
                payload["download"] = download_payload
            payload["pending_photos_ids"] = pending_photos_ids
            yield json.dumps(payload) + "\n"
        except Exception:
            # Si le client coupe la connexion en cours de stream, Django
            # peut lever ici. On loggue mais on ne re-raise pas.
            logger.exception("Stream chatbot interrompu")

    response = StreamingHttpResponse(
        event_generator(),
        content_type="application/x-ndjson; charset=utf-8",
    )
    # Anti-buffering pour nginx (évite que le proxy bufferise tout le body).
    response["X-Accel-Buffering"] = "no"
    response["Cache-Control"] = "no-cache"
    return response


# =============================================================================
# Upload document → indexation RAG (pipeline classique)
# =============================================================================
#
# Reçoit un document en multipart/form-data (champ "file"), l'indexe dans
# ChromaDB scopé au tenant (societe = user.entreprise), et garde une trace
# des document_id en session pour permettre au chatbot de les retrouver.
#
# Formats acceptés : PDF + tout ce que Docling sait lire nativement
# (DOCX, XLSX, CSV, TXT, MD).
# =============================================================================

UPLOAD_MAX_BYTES = 10 * 1024 * 1024  # 10 Mo
ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".csv", ".txt", ".md"}

# Photos uploadées via le bouton + du chatbot (≠ documents RAG).
# Stockées en tmp puis attachées à une Note via l'outil ajouter_note_technique.
PHOTO_MAX_BYTES = 10 * 1024 * 1024  # 10 Mo
ALLOWED_PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}


@login_required
@require_POST
def chatbot_upload_pdf(request):
    upload = request.FILES.get("file")
    if upload is None:
        return JsonResponse({"error": "Aucun fichier reçu (champ 'file')."}, status=400)

    nom_doc = upload.name or "document"
    suffix = Path(nom_doc).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        formats = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        return JsonResponse(
            {"error": f"Format non supporté. Formats acceptés : {formats}."},
            status=400,
        )

    if upload.size and upload.size > UPLOAD_MAX_BYTES:
        return JsonResponse(
            {"error": f"Fichier trop volumineux (> {UPLOAD_MAX_BYTES // (1024 * 1024)} Mo)."},
            status=400,
        )

    societe = request.user.entreprise
    if societe is None:
        return JsonResponse({"error": "Utilisateur sans société associée."}, status=400)

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for chunk in upload.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name

        rag_service = apps.get_app_config("core").rag_service
        document_id = rag_service.indexer_pdf_libre(
            pdf_path=tmp_path,
            societe_id=societe.id,
            nom_doc=nom_doc,
        )

        # Conserve le fichier brut dans media/rag_documents/<societe>/<doc_id><ext>
        # pour permettre la prévisualisation depuis la page « Mes documents ».
        # `file_path` est stocké relatif à MEDIA_ROOT (path traversal-safe côté lecture).
        file_path_rel = None
        try:
            target = _document_storage_path(societe.id, document_id, suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp_path, target)
            tmp_path = None  # consommé : ne pas tenter de unlink en finally
            file_path_rel = str(target.relative_to(settings.MEDIA_ROOT))
        except OSError:
            logger.warning("Impossible de conserver le fichier RAG (doc_id=%s)", document_id)

        # Deux listes en session :
        # - `rag_document_ids` : persistante, source de vérité de la page
        #   « Mes documents » et scope du RAG (le user peut toujours
        #   interroger ses anciens PDFs après un reset).
        # - `rag_session_documents` : éphémère, vidée par `chatbot_reset`.
        #   Sert à déclencher le bypass du router et l'injection du rappel
        #   système (« tu as les PDFs X, Y... uploadés ») uniquement pour
        #   les fichiers de la conversation courante.
        entry = {
            "document_id": document_id,
            "nom": nom_doc,
            "date_ajout": datetime.now().isoformat(timespec="seconds"),
            "file_path": file_path_rel,
        }
        documents = request.session.get("rag_document_ids") or []
        documents.append(entry)
        request.session["rag_document_ids"] = documents

        session_docs = request.session.get("rag_session_documents") or []
        session_docs.append(entry)
        request.session["rag_session_documents"] = session_docs

        request.session.modified = True

        return JsonResponse({
            "ok": True,
            "document_id": document_id,
            "nom_doc": nom_doc,
        })

    except Exception:
        logger.exception("Échec indexation document RAG (user=%s)", request.user.pk)
        return JsonResponse(
            {"error": "Échec de l'indexation du document. Réessayez."},
            status=500,
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                logger.warning("Impossible de supprimer le fichier temp %s", tmp_path)


# =============================================================================
# Upload photo → mise en attente pour attache à une Note via le chatbot
# =============================================================================
#
# Reçoit une photo en multipart/form-data (champ "file"), la sauvegarde dans
# media/notes/media/tmp/<societe>/, et stocke un descripteur en session
# (`pending_photos`). L'orchestrateur consomme cette session quand le LLM
# appelle `ajouter_note_technique` ou `attacher_photos_a_note_existante` et
# crée les NoteMedia correspondants.
# =============================================================================

def _photo_tmp_dir(societe_id: int) -> Path:
    return Path(settings.MEDIA_ROOT) / "notes" / "media" / "tmp" / str(societe_id)


@login_required
@require_POST
def chatbot_upload_photo(request):
    upload = request.FILES.get("file")
    if upload is None:
        return JsonResponse({"error": "Aucune photo reçue (champ 'file')."}, status=400)

    nom = upload.name or "photo"
    suffix = Path(nom).suffix.lower()
    if suffix not in ALLOWED_PHOTO_EXTENSIONS:
        formats = ", ".join(sorted(e.lstrip(".") for e in ALLOWED_PHOTO_EXTENSIONS))
        return JsonResponse(
            {"error": f"Format non supporté. Formats acceptés : {formats}."},
            status=400,
        )

    if upload.size and upload.size > PHOTO_MAX_BYTES:
        return JsonResponse(
            {"error": f"Photo trop volumineuse (> {PHOTO_MAX_BYTES // (1024 * 1024)} Mo)."},
            status=400,
        )

    societe = request.user.entreprise
    if societe is None:
        return JsonResponse({"error": "Utilisateur sans société associée."}, status=400)

    photo_id = uuid.uuid4().hex
    abs_dir = _photo_tmp_dir(societe.id)
    try:
        abs_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.exception("Échec création dossier tmp photos (societe=%s)", societe.id)
        return JsonResponse({"error": "Échec de la sauvegarde de la photo."}, status=500)

    target = abs_dir / f"{photo_id}{suffix}"
    try:
        with open(target, "wb") as fh:
            for chunk in upload.chunks():
                fh.write(chunk)
    except OSError:
        logger.exception("Échec écriture photo tmp (user=%s)", request.user.pk)
        return JsonResponse({"error": "Échec de la sauvegarde de la photo."}, status=500)

    file_path_rel = str(target.relative_to(settings.MEDIA_ROOT))

    pending = request.session.get("pending_photos") or []
    pending.append({
        "photo_id": photo_id,
        "file_path": file_path_rel,
        "nom": nom,
        "uploaded_at": datetime.now().isoformat(timespec="seconds"),
    })
    request.session["pending_photos"] = pending
    request.session.modified = True

    return JsonResponse({
        "ok": True,
        "photo_id": photo_id,
        "nom": nom,
    })


@login_required
@require_POST
def chatbot_remove_photo(request):
    """Retire une photo en attente (clic sur la croix avant envoi du message)."""
    try:
        body = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Body JSON invalide."}, status=400)

    photo_id = (body.get("photo_id") or "").strip()
    if not photo_id:
        return JsonResponse({"error": "photo_id manquant."}, status=400)

    pending = request.session.get("pending_photos") or []
    target = next((p for p in pending if isinstance(p, dict) and p.get("photo_id") == photo_id), None)
    if target is None:
        return JsonResponse({"ok": True, "removed": False})

    rel = target.get("file_path") or ""
    if rel:
        media_root = Path(settings.MEDIA_ROOT).resolve()
        try:
            abs_path = (media_root / rel).resolve()
            # Garde-fou path traversal : refuse tout chemin hors de MEDIA_ROOT.
            if str(abs_path).startswith(str(media_root)) and abs_path.exists():
                abs_path.unlink()
        except OSError:
            logger.warning("Impossible de supprimer la photo tmp %s", rel)

    request.session["pending_photos"] = [
        p for p in pending
        if not (isinstance(p, dict) and p.get("photo_id") == photo_id)
    ]
    request.session.modified = True
    return JsonResponse({"ok": True, "removed": True})
