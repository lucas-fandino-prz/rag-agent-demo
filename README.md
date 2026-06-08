# RAG Agent Demo

Ce projet est une version de démonstration **anonymisée** d'un agent conversationnel RAG (Retrieval-Augmented Generation) développé pour un cas d'usage professionnel : un assistant intelligent capable de répondre aux questions métier d'un utilisateur en interrogeant à la fois une base SQL (Django ORM) et une base vectorielle (ChromaDB) indexant des documents PDF (devis, factures).

> **Note** : ce dépôt contient uniquement le code source à des fins de portfolio. Les clés API ont été masquées, les fichiers de données réels ont été retirés, et toute référence au produit d'origine a été neutralisée. Le code ne peut pas être exécuté tel quel ; il dépend de modèles Django métier (`Chantier`, `Prestation`, `Devis`, `Facture`, etc.) non inclus dans cette démo.

## Architecture

L'agent repose sur **trois briques principales** :

1. **Un orchestrateur** (`core/services/chatbot_orchestrator.py`) qui pilote la boucle de tool-calling OpenAI : il choisit le modèle (`gpt-4o` vs `gpt-4o-mini`), injecte le prompt système, gère l'historique de conversation, et déclenche les confirmations utilisateur pour les actions destructives.
2. **Un routeur d'intent** (`core/services/chatbot_router.py`) qui filtre dynamiquement les ~129 tools disponibles pour ne pas saturer l'attention du LLM — il sélectionne uniquement la ou les **catégories** de tools pertinentes pour le message courant.
3. **Un moteur RAG** (`core/services/RAG_engine.py`) qui indexe les PDF dans ChromaDB (embeddings HuggingFace), applique un filtre multi-tenant strict, et reranke les passages avec un cross-encoder avant de les passer au LLM.

### Schéma global

```mermaid
%%{init: {'theme':'base', 'themeVariables': {'fontFamily':'Segoe UI, Roboto, Arial, sans-serif'}}}%%
flowchart TB
    NAV["<b>NAVIGATEUR</b><br/><i>chatbot.html</i><br/>Vanilla JS · audio · photos"]

    VUE["<b>VUE DJANGO</b><br/><i>views/chatbot.py</i><br/>HTTP · session · streaming NDJSON"]

    WHISPER["<b>WHISPER</b><br/><i>Faster-Whisper — STT local</i><br/>Prétraitement indépendant<br/>(sémaphore · lazy-loading)"]

    ROUTER["<b>ROUTER D'INTENTION</b><br/><i>services/chatbot_router.py</i><br/>Pré-classification gpt-4o-mini<br/>→ 1 à 3 catégories d'outils / 12<br/>(cache LRU 512 entrées)"]

    ORCH["<b>ORCHESTRATEUR</b><br/><i>services/chatbot_orchestrator.py</i><br/>• Boucle de tool-call<br/>• Prompt système (rôle, date)<br/>• Filtres RBAC selon le rôle<br/>• Injection multi-tenant (societe_id)<br/>• Confirmation human-in-the-loop"]

    HIST[("<b>HISTORIQUE</b><br/><i>services/chat_history.py</i><br/>Modèle ChatMessage persisté<br/>(trim ~40 messages)")]

    MR{"<b>Model</b><br/><b>Routing</b>"}

    OPENAI["<b>OpenAI API</b><br/>gpt-4o / gpt-4o-mini<br/>function calling · streaming"]

    TOOLS["<b>CATALOGUE D'OUTILS</b><br/><i>services/chatbot_tools.py</i><br/>~129 outils · 12 catégories<br/>(chantiers, clients, devis, EDC, factures/trésorerie,<br/>personnel/RH, planning, fournitures/matériel,<br/>prestations/prix, saisie heures, notes/tâches, config)<br/>Filtrées par rôle (RBAC)<br/>→ ORM Django / PostgreSQL"]

    RAG["<b>RAG ENGINE</b> — <i>services/RAG_engine.py</i><br/>1. Extraction · Docling (PDF, DOCX, XLSX, CSV, TXT, MD)<br/>2. Chunking hybride structurel (~400 tokens)<br/>3. Embeddings MiniLM-L12-v2 multilingue<br/>4. Vector store ChromaDB · filtre métadonnée societe_id<br/>5. Retrieval bi-encoder top-30 + filtre tenant strict<br/>6. Re-rank BAAI/bge-reranker-v2-m3 → top-5<br/>7. Synthèse gpt-4o-mini · prompt « sources seulement »"]

    NAV <-->|"REST / Streaming NDJSON"| VUE
    VUE -->|"audio"| WHISPER
    WHISPER -->|"texte transcrit"| VUE
    VUE -->|"requête utilisateur"| ORCH
    ORCH -->|"réponse finale"| VUE

    ORCH <-->|"message / catégories"| ROUTER
    ORCH <-->|"load / persist"| HIST

    ORCH --> MR
    MR -->|"gpt-4o ou 4o-mini"| OPENAI
    OPENAI -.->|"Boucle tool-call<br/>(itère jusqu'à la réponse)"| ORCH

    OPENAI <-->|"function call / résultats JSON"| TOOLS
    OPENAI <-->|"query / contexte"| RAG

    classDef frontend fill:#E8F5E9,stroke:#4CAF50,stroke-width:1.5px,color:#2E7D32
    classDef backend  fill:#E3F2FD,stroke:#5852F2,stroke-width:1.5px,color:#1565C0
    classDef orchestrator fill:#DBEAFE,stroke:#1E40AF,stroke-width:2px,color:#1E40AF
    classDef external fill:#FFFFFF,stroke:#10A37F,stroke-width:1.5px,color:#10A37F
    classDef service  fill:#F3F4F6,stroke:#9CA3AF,stroke-width:1.5px,color:#374151
    classDef ai       fill:#EDE9FE,stroke:#8B5CF6,stroke-width:1.5px,color:#6D28D9
    classDef persist  fill:#CCFBF1,stroke:#0F766E,stroke-width:1.5px,color:#115E59
    classDef routing  fill:#FFF7ED,stroke:#F59E0B,stroke-width:1.5px,color:#D97706

    class NAV frontend
    class VUE,ROUTER backend
    class ORCH orchestrator
    class WHISPER service
    class HIST persist
    class MR routing
    class OPENAI external
    class TOOLS,RAG ai
```

**Pipeline** : Audio → Whisper (STT) → texte → Vue Django → Orchestrateur (↔ Historique, ↔ Router d'intention) → Model Routing → OpenAI ⇄ Outils / RAG (boucle tool-call) → Streaming → Navigateur

### Schéma du routeur d'intent

![Schéma du routeur d'intent](docs/chatbot_router_intent.png)

Le routeur intercepte le message utilisateur **avant** l'appel au LLM principal. Il extrait l'intent via un mini-LLM (`gpt-4o-mini`), le mappe sur une ou plusieurs catégories (`clients`, `devis`, `factures_treso`, `personnel_rh`, `etudes_de_cout`, `notes_taches`, etc.), puis n'expose au LLM principal que les schémas de tools de ces catégories.

## Structure du projet

```
rag-agent-demo/
├── core/
│   ├── services/
│   │   ├── chatbot_orchestrator.py     # Boucle tool-calling + prompt système
│   │   ├── chatbot_router.py            # Sélection dynamique des tools
│   │   ├── chatbot_functions.py         # ~80 fonctions métier exposées au LLM
│   │   ├── chatbot_tools.py             # Schémas OpenAI + mapping nom → fn
│   │   ├── chatbot_stt.py               # Speech-To-Text (faster-whisper)
│   │   ├── chat_history.py              # Persistance de l'historique
│   │   ├── RAG_engine.py                # Indexation + retrieval ChromaDB
│   │   ├── devis_indexation.py          # Pipeline d'ingestion devis → RAG
│   │   └── facture_indexation.py        # Pipeline d'ingestion factures → RAG
│   ├── views/
│   │   └── chatbot.py                   # Endpoints HTTP (stream SSE, STT)
│   ├── templates/core/
│   │   └── chatbot.html                 # UI complète (vanilla JS + SSE)
│   └── management/commands/
│       ├── indexer_devis.py             # Commande Django d'indexation devis
│       ├── indexer_factures.py          # Commande Django d'indexation factures
│       └── generer_golden_dataset.py    # Génération auto du dataset d'éval
├── tools/
│   ├── generer_schemas_rag.py           # Diagrammes matplotlib du pipeline RAG
│   ├── generer_schema_router.py         # Diagramme du routeur d'intent
│   └── sample_golden_dataset.py         # Échantillonnage stratifié du dataset
├── tests/rag/
│   ├── evaluator.py                     # Évaluation RAGAS de la pipeline RAG
│   └── debug_q12.py                     # Repro isolée pour debug retrieval
├── data/
│   ├── exemple.txt                      # Document factice (placeholder)
│   └── golden_dataset_exemple.jsonl     # 3 questions factices au format RAGAS
└── docs/
    └── chatbot_router_intent.png        # Schéma du routeur d'intent
```

## Stack technique

| Brique | Technologie |
|---|---|
| Framework backend | Django 5.1 |
| LLM (production) | OpenAI `gpt-4o` / `gpt-4o-mini` |
| Embeddings | HuggingFace (sentence-transformers) |
| Base vectorielle | ChromaDB (persistante locale) |
| Reranker | Cross-encoder HuggingFace |
| Parsing PDF | Docling (DocumentConverter) |
| Speech-To-Text | faster-whisper (singleton thread-safe) |
| Évaluation | RAGAS (faithfulness, answer_correctness, context_precision/recall) |
| UI | Vanilla JS + Server-Sent Events (streaming token-by-token) |

## Concepts mis en œuvre

- **Tool-calling avec boucle de confirmation** : suppression de client / personnel / EDC, téléchargement de devis, suppression de document → l'agent ne valide qu'après un « oui » explicite, et stocke l'état pendant en session.
- **Routage d'intent à 2 niveaux** : un mini-LLM choisit la/les catégories de tools à exposer, ce qui évite d'envoyer 128 schémas à `gpt-4o` (dilution d'attention + coût).
- **Isolation multi-tenant stricte** : tous les retrievals Chroma sont filtrés par `societe_id` côté metadata + revalidés par un `Devis.objects.filter(societe=...)` côté ORM, pour bloquer toute fuite cross-tenant même si Chroma renvoyait un faux positif.
- **Prompt système structuré** : règle absolue de scope (refus hors-métier en une phrase variée), permissions par rôle (gestionnaire / conducteur / chef / ouvrier), distinction explicite SQL vs RAG selon le type de question.
- **Évaluation RAGAS automatisée** : le golden dataset est généré à partir des entités SQL réelles (ground truth = ORM), puis échantillonné de manière stratifiée pour 250 questions, et joué contre la pipeline RAG seule (sans orchestrateur) pour mesurer `faithfulness`, `answer_correctness`, `context_precision/recall` et `answer_relevancy`.

## Configuration

Créer un fichier `.env` à la racine du projet :

```env
OPENAI_API_KEY=VOTRE_CLE_API
```

Les clés API sont lues via `django.conf.settings` (jamais en dur dans le code).

## Avertissement

- Le code source ici présent dépend de **modèles Django métier** (`Chantier`, `Prestation`, `Devis`, `Facture`, `EtudeDeCout`, `Personnel`, `Societe`, etc.) qui ne sont **pas inclus** dans ce dépôt. Il ne peut donc pas être exécuté en l'état — il sert de **vitrine d'architecture et de pratiques** plus que de projet runnable.
- Les fichiers `data/exemple.txt` et `data/golden_dataset_exemple.jsonl` sont des **placeholders factices** ; le pipeline d'indexation et le harness d'évaluation attendent en production de vrais devis/factures PDF et un golden dataset de centaines de questions.
- L'historique conversationnel, les snapshots de session, et les uploads de fichiers utilisent des champs et tables Django qui ne sont pas livrés ici.

## Licence

Code privé reproduit à titre de **démonstration de compétences** dans le cadre d'un portfolio. Toute réutilisation commerciale ou redistribution requiert l'accord explicite de l'auteur.
