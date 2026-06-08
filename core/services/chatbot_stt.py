# core/services/chatbot_stt.py
# ============================================================
# Pipeline Speech-To-Text du chatbot (faster-whisper).
#
# - Singleton du modèle Whisper (lazy + thread-safe)
# - Endpoint Django de transcription d'un audio uploadé
# ============================================================

import logging
import os
import tempfile
import threading

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.views.decorators.http import require_POST


logger = logging.getLogger(__name__)


# --- Singleton du modèle ---
_model_whisper = None
_whisper_lock = threading.Lock()


def get_whisper_model():
    """
    Charge le modèle Whisper à la première utilisation.
    Thread-safe (double-checked locking) pour Gunicorn multi-thread.
    """
    global _model_whisper
    if _model_whisper is not None:
        return _model_whisper

    with _whisper_lock:
        if _model_whisper is None:
            from faster_whisper import WhisperModel  # import lazy
            logger.info("Chargement du modèle Whisper (%s, %s)…",
                        settings.WHISPER_MODEL_SIZE,
                        settings.WHISPER_DEVICE)
            _model_whisper = WhisperModel(
                settings.WHISPER_MODEL_SIZE,
                device=settings.WHISPER_DEVICE,
                compute_type=settings.WHISPER_COMPUTE_TYPE,
            )
            logger.info("Modèle Whisper prêt.")
    return _model_whisper


# --- Endpoint HTTP ---
MAX_AUDIO_SIZE = 25 * 1024 * 1024
ALLOWED_MIME = {"audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/wav"}
_whisper_semaphore = threading.Semaphore(2)


@login_required
@require_POST
def transcribe_audio(request):
    audio_file = request.FILES.get('audio_file')
    if not audio_file:
        return JsonResponse({'error': 'Aucun fichier audio reçu.'}, status=400)

    # 1. Validations de base
    if audio_file.content_type not in ALLOWED_MIME:
        return JsonResponse({'error': 'Format de fichier non supporté.'}, status=400)

    if audio_file.size < 1000:
        return JsonResponse({'error': 'Enregistrement trop court.'}, status=400)

    if audio_file.size > MAX_AUDIO_SIZE:
        return JsonResponse({'error': 'Fichier trop volumineux.'}, status=400)

    tmp = None
    try:
        # 2. Préparation du fichier temporaire
        ext = os.path.splitext(audio_file.name)[1] or '.webm'
        tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
        for chunk in audio_file.chunks():
            tmp.write(chunk)
        tmp.close()

        # 3. Transcription protégée par sémaphore
        with _whisper_semaphore:
            logger.info(f"Sémaphore acquis pour {audio_file.name}")

            model = get_whisper_model()
            segments, info = model.transcribe(
                tmp.name,
                beam_size=5,
                language="fr",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500}
            )
            text = " ".join([segment.text for segment in segments]).strip()

        logger.info(f"Transcription OK : langue={info.language}, texte='{text[:80]}...'")
        return JsonResponse({'text': text})

    except Exception as e:
        logger.error(f"Erreur transcription audio : {e}", exc_info=True)
        return JsonResponse({'error': 'Erreur lors de la transcription.'}, status=500)
    finally:
        if tmp and os.path.exists(tmp.name):
            os.unlink(tmp.name)
