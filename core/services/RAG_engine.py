# =====================================================================
# RAG (devis)
# =====================================================================

import os
import uuid
from functools import cached_property

from django.conf import settings

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder

from core.models import Devis


# Le modèle d'embedding tronque silencieusement au-delà de ~512 tokens.
# On chunke à 400 pour garder une marge de sécurité (le contextualize de
# Docling rajoute les headings/captions en préfixe → ne pas saturer).
_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_CHUNK_MAX_TOKENS = 400

# Cross-encoder de reranking. Contrairement au bi-encoder qui compare deux
# embeddings indépendants, le cross-encoder voit (query, passage) ensemble
# et capte les correspondances fines (négations, chiffres, entités) que le
# MiniLM multilingue rate. bge-reranker-v2-m3 est SOTA multilingue, gère
# bien le FR technique (devis/factures) et reste raisonnable en taille.
_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
# Pool de candidats envoyé au reranker. Large pour couvrir les vraies bonnes
# réponses cachées en position 10-25 du bi-encoder, le reranker fera le tri.
_RERANK_FETCH_K = 30
# Nombre de chunks effectivement retournés au LLM après reranking.
_FINAL_K = 5


def _docling_chunks_to_documents(dl_doc, chunker, extra_metadata=None, text_prefix=None):
    """
    Convertit les chunks Docling en `Document` LangChain prêts pour Chroma.

    Stratégie :
    - HybridChunker s'appuie sur l'arbre logique du document (sections,
      tableaux, listes) extrait par Docling — pas sur le markdown sérialisé.
      Une cellule de tableau, un paragraphe de section, un item de liste sont
      respectés ; on ne coupe plus au caractère N.
    - `chunker.contextualize(chunk)` rajoute en préfixe les headings/captions
      du parent ("# Section 4 > ## Lot arrosage > ..."). Pour un chunk sans
      contexte propre (ligne de tableau isolée), ça injecte gratuitement
      l'info qui le relie au reste du document → l'embedding capture la
      sémantique de la section, pas juste celle de la ligne.
    - `text_prefix` (optionnel) est ajouté en tête de CHAQUE chunk produit.
      Sert à propager le contexte cross-section dont l'arbre Docling ne se
      souvient pas — typiquement le nom de l'EDC parente et la référence du
      devis, qui figurent dans le PDF mais dans un chunk séparé du chunk
      contenant les lignes (HybridChunker découpe par section). Sans ça, le
      retriever ramène le bon chunk de lignes mais sans ancrage au document
      parent → le LLM ne peut pas valider à quelle EDC/devis appartient
      l'info.
    - Bornage en tokens via le tokenizer du modèle d'embedding : impossible
      qu'un chunk dépasse la fenêtre du modèle et se retrouve tronqué.

    Marche identiquement sur PDF, DOCX, XLSX, HTML — c'est la structure du
    document qui dicte la découpe, pas une heuristique format-spécifique.
    """
    base_metadata = extra_metadata or {}
    documents = []
    prefix_str = f"{text_prefix.strip()}\n" if text_prefix and text_prefix.strip() else ""
    # `chunk_index` = position du chunk dans l'ordre du document (HybridChunker
    # yields en parcours top-down de l'arbre logique). Stocké en metadata pour
    # permettre, à la lecture, de restaurer l'ordre original du document : MMR
    # retourne les chunks par diversité, pas par position, ce qui faisait
    # arriver au LLM les sections d'un même Excel/PDF dans le désordre.
    for idx, chunk in enumerate(chunker.chunk(dl_doc=dl_doc)):
        text = chunker.contextualize(chunk=chunk)
        if not text or not text.strip():
            continue

        meta = dict(base_metadata)
        meta["chunk_index"] = idx
        # Headings du chunk si présents → métadonnée recherchable + traçabilité
        chunk_headings = getattr(chunk.meta, "headings", None) or []
        if chunk_headings:
            meta["headings"] = " > ".join(str(h) for h in chunk_headings)

        documents.append(Document(page_content=prefix_str + text, metadata=meta))
    return documents


def _client_display_name(client) -> str:
    """Nom du client tel qu'il apparaît dans les questions du golden dataset.

    Aligné sur `_client_label` du générateur : raison sociale d'abord (B2B),
    sinon prénom+nom (B2C). Ce choix garantit que le préfixe injecté dans le
    chunk matche tokenwise les questions générées (« Quel client est associé
    à… ? »), maximisant la similarité du retriever sans hack.
    """
    if client is None:
        return ""
    if getattr(client, "raison_sociale", None):
        return client.raison_sociale
    full = f"{getattr(client, 'prenom', '') or ''} {getattr(client, 'nom', '') or ''}".strip()
    return full


class RAGService:
    def __init__(self):
          self.db_path = os.path.join(settings.BASE_DIR, "db_local_chroma")
          os.makedirs(self.db_path, exist_ok=True)                                                                                                                                                                                 
    
    @cached_property                                                                                                                                                                                                             
    def converter(self):                                                                                                                                                                                                       
          return DocumentConverter()                                                                                                                                                                                               
                                                                                                                                                                                                                                 
    @cached_property
    def embeddings(self):
        return HuggingFaceEmbeddings(model_name=_EMBEDDING_MODEL)

    @cached_property
    def chunker(self):
        # Tokenizer aligné sur le modèle d'embedding → la borne `max_tokens`
        # garantit que le chunk produit tient dans la fenêtre du modèle
        # (sinon Chroma indexerait un texte tronqué silencieusement).
        return HybridChunker(tokenizer=_EMBEDDING_MODEL, max_tokens=_CHUNK_MAX_TOKENS)

    @cached_property
    def vector_db(self):
        return Chroma(
            persist_directory=self.db_path,
            embedding_function=self.embeddings,
        )

    @cached_property
    def reranker(self):
        # Chargé paresseusement (~568MB téléchargés au premier appel, puis
        # mis en cache disque par HuggingFace).
        return CrossEncoder(_RERANKER_MODEL)

    def indexer_devis(self, pdf_path, devis_obj):
        """
        Prend un chemin de fichier et un objet Devis Django.
        Extrait, découpe et stocke dans ChromaDB avec les métadonnées.
        """
        # A. Extraction Docling (arbre logique du document)
        try:
            print("⏳ Extraction Docling en cours (cela peut prendre 30s)...")
            result = self.converter.convert(pdf_path)
            print("✅ Extraction terminée")
        except Exception as e:
            print(f"❌ ERREUR DOCLING : {str(e)}")
            return False

        # B. Chunking structurel (HybridChunker : sections, tables, listes)
        # Le préfixe injecté dans chaque chunk porte le contexte cross-section
        # (réf devis + EDC parente + client) — sans lui, le chunk avec les
        # lignes ne sait pas à quel EDC il appartient et le LLM hallucine.
        prefix_parts = [f"Devis {devis_obj.reference}"]
        if devis_obj.etude_id and getattr(devis_obj.etude, "denomination", None):
            prefix_parts.append(f"EDC « {devis_obj.etude.denomination} »")
        client_lbl = _client_display_name(devis_obj.client)
        if client_lbl:
            prefix_parts.append(f"Client {client_lbl}")
        text_prefix = "[" + " | ".join(prefix_parts) + "]"

        print("✂️ Découpage structurel du document...")
        chunks = _docling_chunks_to_documents(
            result.document,
            self.chunker,
            extra_metadata={
                "societe_id": devis_obj.societe.id,
                "devis_id": devis_obj.pk,
                "reference": devis_obj.reference,
                "client_nom": devis_obj.client.nom if devis_obj.client else "",
                "is_valide": devis_obj.valide,
                "source": os.path.basename(pdf_path),
            },
            text_prefix=text_prefix,
        )
        print(f"📦 {len(chunks)} chunks créés.")

        # C. Nettoyage des anciens vecteurs liés à ce devis
        try:
            self.vector_db.delete(where={"devis_id": devis_obj.pk})
        except Exception:
            print(f"Info: Rien à supprimer pour le devis {devis_obj.pk}")

        # D. Insertion
        print("💾 Enregistrement dans ChromaDB...")
        self.vector_db.add_documents(documents=chunks)
        print(f"✅ INDEXATION RÉUSSIE : {len(chunks)} fragments ajoutés pour le devis {devis_obj.pk}")

        return True

    def indexer_facture(self, pdf_path, facture_obj):
        """
        Prend un chemin de fichier et un objet Facture Django.
        Extrait, découpe et stocke dans ChromaDB avec les métadonnées.
        """
        # A. Extraction Docling
        try:
            print("⏳ Extraction Docling en cours (cela peut prendre 30s)...")
            result = self.converter.convert(pdf_path)
            print("✅ Extraction terminée")
        except Exception as e:
            print(f"❌ ERREUR DOCLING : {str(e)}")
            return False

        # B. Chunking structurel — préfixe = réf facture + client. On omet
        # l'EDC ici (une facture n'est pas toujours liée à une EDC, et le
        # devis lié est déjà indexé séparément avec son propre préfixe).
        prefix_parts = [f"Facture {facture_obj.numero or f'brouillon #{facture_obj.pk}'}"]
        client_lbl = _client_display_name(facture_obj.client)
        if client_lbl:
            prefix_parts.append(f"Client {client_lbl}")
        text_prefix = "[" + " | ".join(prefix_parts) + "]"

        print("✂️ Découpage structurel du document...")
        chunks = _docling_chunks_to_documents(
            result.document,
            self.chunker,
            extra_metadata={
                "societe_id": facture_obj.societe.id,
                "facture_id": facture_obj.pk,
                "numero": facture_obj.numero or "",
                "client_nom": facture_obj.client.nom if facture_obj.client else "",
                "is_avoir": facture_obj.is_avoir,
                "statut": facture_obj.statut,
                "source": os.path.basename(pdf_path),
            },
            text_prefix=text_prefix,
        )
        print(f"📦 {len(chunks)} chunks créés.")

        # B bis. Chunk synthétique ORM pour les lignes de facture.
        # Pourquoi : Docling rate systématiquement l'extraction de la table
        # de lignes dans les PDFs factures (tables imbriquées dans le
        # template). Mesuré : les chunks PDF ne contiennent que le pied
        # (TVA, conditions) et pas les lignes — impossible pour le retriever
        # de remonter une ligne précise (recall=0 sur "quantité facturée
        # X sur facture Y"). Une facture émise est figée contractuellement
        # (cf. `facture_indexation.py`) → l'ORM ne peut pas diverger du
        # PDF. La crainte d'hallucination de l'ancien `indexer_depuis_orm`
        # concernait les devis brouillons mutables, pas ce cas-là.
        lignes_doc = self._build_facture_lignes_chunk(facture_obj)
        if lignes_doc is not None:
            chunks.append(lignes_doc)
            print(f"➕ chunk synthétique ORM ajouté ({len(lignes_doc.page_content)} chars)")

        # C. Purge des anciens vecteurs liés à cette facture (idempotence)
        try:
            self.vector_db.delete(where={"facture_id": facture_obj.pk})
        except Exception:
            print(f"Info: Rien à supprimer pour la facture {facture_obj.pk}")

        # D. Insertion
        print("💾 Enregistrement dans ChromaDB...")
        self.vector_db.add_documents(documents=chunks)
        print(f"✅ INDEXATION RÉUSSIE : {len(chunks)} fragments ajoutés pour la facture {facture_obj.pk}")

        return True

    def _build_facture_lignes_chunk(self, facture_obj):
        """Document synthétique listant les lignes de la facture depuis l'ORM.

        Format dense et lisible (pas de codes opaques type `P004` qu'on a
        sur les chunks PDF) : une ligne par LigneFacture avec désignation,
        quantité+unité, PU HT, TVA. Préfixé comme les chunks PDF pour
        porter le contexte facture + client.
        """
        lignes = list(facture_obj.lignes.all().order_by("ordre", "id"))
        if not lignes:
            return None

        prefix_parts = [f"Facture {facture_obj.numero or f'brouillon #{facture_obj.pk}'}"]
        client_lbl = _client_display_name(facture_obj.client)
        if client_lbl:
            prefix_parts.append(f"Client {client_lbl}")
        prefix = "[" + " | ".join(prefix_parts) + "]"

        body = ["LIGNES DE LA FACTURE :"]
        for l in lignes:
            # Format quantité : 1.00 → "1", 1.50 → "1.5" (lisible).
            qte_str = f"{l.quantite}"
            if "." in qte_str:
                qte_str = qte_str.rstrip("0").rstrip(".")
            body.append(
                f"- {l.designation} | quantité {qte_str} {l.unite or ''} | "
                f"PU HT {l.prix_unitaire_ht} € | TVA {l.taux_tva}%"
            )

        return Document(
            page_content=prefix + "\n" + "\n".join(body),
            metadata={
                "societe_id": facture_obj.societe.id,
                "facture_id": facture_obj.pk,
                "numero": facture_obj.numero or "",
                "client_nom": facture_obj.client.nom if facture_obj.client else "",
                "is_avoir": facture_obj.is_avoir,
                "statut": facture_obj.statut,
                "source": "orm_lignes",
                "kind": "lignes_synthetique",
                "chunk_index": -1,
            },
        )

    def indexer_pdf_libre(self, pdf_path, societe_id, nom_doc):
        """
        Indexe un PDF générique (non lié à un Devis) pour la pipeline RAG classique.

        Génère un document_id stable pour permettre la suppression / le re-indexing
        et scope la recherche au tenant via societe_id.
        """
        document_id = uuid.uuid4().hex
        print(f"\n🚀 [RAG] DÉBUT INDEXATION : {nom_doc} (Société: {societe_id})", flush=True)

        try:
            # A. Extraction Docling (arbre logique du document)
            print("⏳ Extraction Docling en cours (Analyse structurelle)...", flush=True)
            result = self.converter.convert(pdf_path)
            print("✅ Extraction terminée", flush=True)

            # B. Chunking structurel via HybridChunker.
            # Préfixe les headings/captions parents → l'embedding capture
            # le contexte de la section, pas juste celui d'une ligne isolée.
            print("✂️ Découpage structurel du document...", flush=True)
            chunks = _docling_chunks_to_documents(
                result.document,
                self.chunker,
                extra_metadata={
                    "societe_id": societe_id,
                    "document_id": document_id,
                    "source": nom_doc,
                    "kind": "pdf_libre",
                },
            )
            print(f"📦 {len(chunks)} fragments créés.", flush=True)

            # D. Insertion dans ChromaDB
            print(f"💾 Insertion de {len(chunks)} vecteurs dans ChromaDB...", flush=True)
            self.vector_db.add_documents(documents=chunks)
            print(f"✨ INDEXATION RÉUSSIE : ID Document = {document_id}\n", flush=True)
            
            return document_id

        except Exception as e:
            print(f"❌ ERREUR CRITIQUE lors de l'indexation de {nom_doc} : {str(e)}", flush=True)
            # Il est important de renvoyer None ou de re-raise pour que ta vue sache que ça a échoué
            return None

    def rechercher(self, question, societe_id, devis_id=None, facture_id=None, document_ids=None, target_document_id=None):
        """
        Recherche les chunks les plus pertinents dans ChromaDB.

        Args:
            question: requête en langage naturel.
            societe_id: tenant — toujours appliqué.
            devis_id: scope STRICT à un devis précis (filtre Chroma + post-filtre).
            facture_id: scope STRICT à une facture/avoir précis (`int`) OU
                à un ensemble de factures (liste/tuple d'`int`, typiquement
                toutes les factures d'un même client). Utilise `$in` côté
                Chroma quand plusieurs IDs sont fournis.
            target_document_id: scope STRICT à un document uploadé précis
                (filtre Chroma + post-filtre). Utilisé quand l'utilisateur
                cite un PDF par son nom (ex : « résume le PDF X »).
            document_ids: allowlist des document_id autorisés (post-filtre
                uniquement, jamais utilisée pour scoper Chroma). Sert à
                empêcher qu'un chunk d'un PDF uploadé par un autre user
                remonte si la métadonnée societe_id est corrompue. À passer
                systématiquement = liste des PDFs visibles par l'utilisateur.
        """

        vector_db = Chroma(persist_directory=self.db_path, embedding_function=self.embeddings)
        document_ids = list(document_ids or [])

        # Normalisation `facture_id` : accepte `int` ou itérable. Liste vide
        # = pas de scope facture (équivalent à None) — laisse le RAG tomber
        # sur le scope société large.
        facture_ids_scope = None
        if facture_id is not None:
            if isinstance(facture_id, (list, tuple, set)):
                facture_ids_scope = [int(x) for x in facture_id if x is not None]
            else:
                facture_ids_scope = [int(facture_id)]
            if not facture_ids_scope:
                facture_ids_scope = None

        # Stratégie de filtrage Chroma :
        # - scope STRICT (devis_id, facture_id(s) OU target_document_id) → on
        #   contraint le pool pour MMR. Sinon, MMR (k=15, fetch_k=40) puise
        #   dans toute la société et mélange chunks du document visé avec
        #   chunks d'autres devis/factures/PDFs.
        # - sans scope strict → on garde la pool large (societe seul) pour
        #   que le RAG puisse retrouver un devis/une facture par son nom de
        #   client / référence même quand des PDFs sont par ailleurs présents.
        # Le post-filtre Python plus bas reste le garde-fou de sécurité
        # (validation devis_id/facture_id ∈ société + document_id ∈ allowlist).
        if devis_id:
            search_filter = {"$and": [{"societe_id": societe_id}, {"devis_id": devis_id}]}
        elif facture_ids_scope:
            if len(facture_ids_scope) == 1:
                facture_clause = {"facture_id": facture_ids_scope[0]}
            else:
                facture_clause = {"facture_id": {"$in": facture_ids_scope}}
            search_filter = {"$and": [{"societe_id": societe_id}, facture_clause]}
        elif target_document_id:
            search_filter = {
                "$and": [
                    {"societe_id": societe_id},
                    {"document_id": target_document_id},
                ]
            }
        else:
            search_filter = {"societe_id": societe_id}

        # Pipeline en 2 étages : bi-encoder (similarity_search) pour récupérer
        # un large pool de candidats vite, puis cross-encoder (reranker) pour
        # noter finement chaque (question, chunk) ensemble. On laisse tomber
        # MMR : sa diversité aidait quand on n'avait pas de reranker (sinon
        # k=5 chunks similarity étaient des quasi-duplicats), mais le
        # cross-encoder fait mieux le boulot — il sait reconnaître que deux
        # chunks quasi-identiques répondent tous deux à la question, et il
        # n'élimine PAS le bon chunk juste parce qu'il ressemble au précédent.
        candidates = vector_db.similarity_search(
            question,
            k=_RERANK_FETCH_K,
            filter=search_filter,
        )

        # Double-filtre côté Python pour empêcher toute fuite cross-tenant si
        # le filtre Chroma échoue (métadonnée corrompue / manquante) :
        # - chunks liés à un Devis : on vérifie via l'ORM que le devis_id
        #   appartient bien à la société.
        # - chunks liés à une Facture : idem via Facture.
        # - chunks "pdf_libre" : on les accepte uniquement si leur document_id
        #   est dans l'allowlist passée par l'appelant (typiquement issue de
        #   la session du user, donc déjà liée à son tenant).
        # Appliqué AVANT rerank pour ne pas gaspiller du compute cross-encoder
        # sur des chunks qui seront de toute façon rejetés.
        devis_ids_remontes = {
            doc.metadata.get("devis_id")
            for doc in candidates
            if doc.metadata.get("devis_id") is not None
        }
        if devis_ids_remontes:
            devis_ids_autorises = set(
                Devis.objects.filter(
                    societe_id=societe_id,
                    pk__in=devis_ids_remontes,
                ).values_list("pk", flat=True)
            )
        else:
            devis_ids_autorises = set()

        facture_ids_remontes = {
            doc.metadata.get("facture_id")
            for doc in candidates
            if doc.metadata.get("facture_id") is not None
        }
        if facture_ids_remontes:
            from core.models import Facture
            facture_ids_autorises = set(
                Facture.objects.filter(
                    societe_id=societe_id,
                    pk__in=facture_ids_remontes,
                ).values_list("pk", flat=True)
            )
        else:
            facture_ids_autorises = set()

        document_ids_autorises = set(document_ids)

        docs_filtres = []
        for doc in candidates:
            meta = doc.metadata
            d_id = meta.get("devis_id")
            f_id = meta.get("facture_id")
            doc_id = meta.get("document_id")
            if d_id is not None and d_id in devis_ids_autorises:
                docs_filtres.append(doc)
            elif f_id is not None and f_id in facture_ids_autorises:
                docs_filtres.append(doc)
            elif doc_id is not None and doc_id in document_ids_autorises:
                docs_filtres.append(doc)

        if not docs_filtres:
            return "Aucun document trouvé pour cette recherche."

        # Reranking : cross-encoder note (question, chunk) en une seule passe
        # — pas deux embeddings projetés puis comparés en cosinus. Capte les
        # correspondances fines (chiffre exact, entité nommée, négation) qui
        # font la différence sur context_precision. Coût : O(N) inférences
        # (~50-150ms pour N=30 sur CPU local, négligeable côté UX).
        pairs = [(question, doc.page_content) for doc in docs_filtres]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(docs_filtres, scores), key=lambda pair: pair[1], reverse=True)
        top_docs = [doc for doc, _ in ranked[:_FINAL_K]]

        # On garde l'ordre du reranker (relevance décroissante). RAGAS
        # context_precision pondère par position : le chunk le plus pertinent
        # en tête maximise la métrique. Le re-tri par chunk_index existait
        # pour compenser la diversité MMR — ne sert plus avec un reranker.
        return "\n\n---\n\n".join(doc.page_content for doc in top_docs)