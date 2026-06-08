"""
API REST - Diccionario Neuronal de Ideas

Endpoints para:
- Buscar palabras relacionadas
- Encontrar sinónimos/antónimos
- Resolver analogías
- Explorar relaciones semánticas
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import logging

from nlp.embeddings import WordEmbeddings, get_embeddings, load_default_model
from nlp.similarity import find_related_concepts

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Crear app FastAPI
app = FastAPI(
    title="Diccionario Neuronal de Ideas",
    description="API para encontrar relaciones semánticas entre palabras",
    version="1.0.0"
)

# Configurar CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelos Pydantic para request/response
class RelatedWordsRequest(BaseModel):
    word: str
    top_n: int = 10

class RelatedWordsResponse(BaseModel):
    word: str
    related: List[dict]
    synonyms: List[str]
    antonyms: List[str]

class AnalogyRequest(BaseModel):
    word1: str
    word2: str
    word3: str
    top_n: int = 5

class SimilarityRequest(BaseModel):
    word1: str
    word2: str


# Variables globales
embeddings: WordEmbeddings = None


@app.on_event("startup")
async def startup_event():
    """Cargar modelos al iniciar"""
    global embeddings
    logger.info("Cargando modelo de embeddings...")
    embeddings = load_default_model()
    if embeddings:
        logger.info(f"Modelo cargado: {len(embeddings)} palabras")
    else:
        logger.warning("No se pudo cargar modelo. Algunas funciones no estarán disponibles.")


@app.get("/")
async def root():
    """Endpoint raíz"""
    return {
        "name": "Diccionario Neuronal de Ideas",
        "version": "1.0.0",
        "status": "running",
        "model_loaded": embeddings is not None
    }


@app.get("/health")
async def health():
    """Health check"""
    return {"status": "healthy"}


@app.post("/related", response_model=RelatedWordsResponse)
async def get_related_words(request: RelatedWordsRequest):
    """
    Obtener palabras relacionadas a una palabra dada.

    Combina:
    - Similitud semántica (embeddings)
    - Sinónimos/antónimos (WordNet si disponible)
    """
    if not embeddings:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    word = request.word.lower().strip()

    if word not in embeddings:
        raise HTTPException(status_code=404, detail=f"Palabra '{word}' no encontrada en vocabulario")

    # Obtener palabras similares por embeddings
    similar = embeddings.most_similar(word, top_n=request.top_n)

    # Formatear respuesta
    related = [
        {"word": w, "similarity": round(s, 4), "type": "semantic"}
        for w, s in similar
    ]

    # Intentar obtener sinónimos/antónimos (simplificado)
    synonyms = [w for w, s in similar[:5] if s > 0.7]
    antonyms = []  # Requeriría WordNet o lista manual

    return RelatedWordsResponse(
        word=word,
        related=related,
        synonyms=synonyms,
        antonyms=antonyms
    )


@app.get("/similar")
async def get_similar_words(
    word: str = Query(..., description="Palabra a buscar"),
    top_n: int = Query(10, ge=1, le=100, description="Número de resultados")
):
    """Obtener palabras más similares"""
    if not embeddings:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    word = word.lower().strip()

    if word not in embeddings:
        raise HTTPException(status_code=404, detail=f"Palabra '{word}' no encontrada")

    similar = embeddings.most_similar(word, top_n=top_n)

    return {
        "query": word,
        "results": [
            {"word": w, "similarity": round(s, 4)}
            for w, s in similar
        ]
    }


@app.post("/similarity")
async def calculate_similarity(request: SimilarityRequest):
    """Calcular similitud entre dos palabras"""
    if not embeddings:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    word1 = request.word1.lower().strip()
    word2 = request.word2.lower().strip()

    similarity = embeddings.similarity(word1, word2)

    return {
        "word1": word1,
        "word2": word2,
        "similarity": round(similarity, 4),
        "interpretation": interpret_similarity(similarity)
    }


@app.post("/analogy")
async def solve_analogy(request: AnalogyRequest):
    """
    Resolver analogía: A es a B como C es a ?

    Ejemplo: rey es a hombre como reina es a ?
    """
    if not embeddings:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    results = embeddings.analogy(
        request.word1,
        request.word2,
        request.word3,
        top_n=request.top_n
    )

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No se encontraron resultados para esta analogía"
        )

    return {
        "query": f"{request.word1} es a {request.word2} como {request.word3} es a ?",
        "results": [
            {"word": w, "similarity": round(s, 4)}
            for w, s in results
        ]
    }


@app.get("/vocabulary/check/{word}")
async def check_word(word: str):
    """Verificar si una palabra está en el vocabulario"""
    if not embeddings:
        raise HTTPException(status_code=503, detail="Modelo no cargado")

    word = word.lower().strip()
    exists = word in embeddings

    return {
        "word": word,
        "in_vocabulary": exists
    }


@app.get("/vocabulary/stats")
async def vocabulary_stats():
    """Obtener estadísticas del vocabulario"""
    if not embeddings:
        return {
            "model_loaded": False,
            "vocabulary_size": 0,
            "dimension": 0
        }

    return {
        "model_loaded": True,
        "vocabulary_size": len(embeddings),
        "dimension": embeddings.dimension
    }


def interpret_similarity(similarity: float) -> str:
    """Interpretar valor de similitud"""
    if similarity >= 0.8:
        return "Muy similares (posibles sinónimos)"
    elif similarity >= 0.6:
        return "Bastante relacionadas"
    elif similarity >= 0.4:
        return "Moderadamente relacionadas"
    elif similarity >= 0.2:
        return "Ligeramente relacionadas"
    else:
        return "Poco o nada relacionadas"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
