"""
Módulo de Embeddings de Palabras

Carga y maneja modelos de word embeddings (Word2Vec, GloVe, fastText)
para encontrar relaciones semánticas entre palabras.
"""

import os
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class WordEmbeddings:
    """
    Clase para manejar embeddings de palabras.

    Soporta:
    - Word2Vec (via gensim)
    - GloVe (formato texto)
    - fastText (via gensim)
    """

    def __init__(self, model_path: str = None, model_type: str = 'word2vec'):
        """
        Args:
            model_path: Ruta al archivo del modelo
            model_type: 'word2vec', 'glove', o 'fasttext'
        """
        self.model = None
        self.model_type = model_type
        self.word_vectors = {}
        self.dimension = 0

        if model_path:
            self.load_model(model_path, model_type)

    def load_model(self, model_path: str, model_type: str = 'word2vec'):
        """Cargar modelo de embeddings"""
        logger.info(f"Cargando modelo {model_type} desde {model_path}")

        if model_type == 'word2vec':
            self._load_word2vec(model_path)
        elif model_type == 'glove':
            self._load_glove(model_path)
        elif model_type == 'fasttext':
            self._load_fasttext(model_path)
        else:
            raise ValueError(f"Tipo de modelo no soportado: {model_type}")

        logger.info(f"Modelo cargado. Vocabulario: {len(self.word_vectors)} palabras")

    def _load_word2vec(self, path: str):
        """Cargar modelo Word2Vec"""
        try:
            from gensim.models import KeyedVectors
            self.model = KeyedVectors.load_word2vec_format(path, binary=True)
            self.word_vectors = {word: self.model[word] for word in self.model.key_to_index}
            self.dimension = self.model.vector_size
        except Exception as e:
            logger.error(f"Error cargando Word2Vec: {e}")
            raise

    def _load_glove(self, path: str):
        """Cargar modelo GloVe (formato texto)"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    word = parts[0]
                    vector = np.array([float(x) for x in parts[1:]])
                    self.word_vectors[word] = vector

                    if self.dimension == 0:
                        self.dimension = len(vector)
        except Exception as e:
            logger.error(f"Error cargando GloVe: {e}")
            raise

    def _load_fasttext(self, path: str):
        """Cargar modelo fastText"""
        try:
            from gensim.models import FastText
            self.model = FastText.load(path)
            self.word_vectors = {word: self.model.wv[word] for word in self.model.wv.key_to_index}
            self.dimension = self.model.wv.vector_size
        except Exception as e:
            logger.error(f"Error cargando fastText: {e}")
            raise

    def get_vector(self, word: str) -> Optional[np.ndarray]:
        """Obtener vector de una palabra"""
        word = word.lower()
        return self.word_vectors.get(word)

    def similarity(self, word1: str, word2: str) -> float:
        """
        Calcular similitud coseno entre dos palabras.

        Returns:
            float: Similitud entre -1 y 1 (1 = idénticos)
        """
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)

        if vec1 is None or vec2 is None:
            return 0.0

        # Similitud coseno
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot / (norm1 * norm2))

    def most_similar(self, word: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """
        Encontrar palabras más similares a una palabra dada.

        Args:
            word: Palabra de consulta
            top_n: Número de resultados

        Returns:
            Lista de (palabra, similitud)
        """
        word = word.lower()
        target_vec = self.get_vector(word)

        if target_vec is None:
            return []

        similarities = []
        for other_word, vec in self.word_vectors.items():
            if other_word != word:
                sim = self._cosine_similarity(target_vec, vec)
                similarities.append((other_word, sim))

        # Ordenar por similitud descendente
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

    def analogy(self, word1: str, word2: str, word3: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Resolver analogías: word1 es a word2 como word3 es a ?

        Ejemplo: "rey" es a "hombre" como "reina" es a "mujer"

        Args:
            word1, word2, word3: Palabras de la analogía
            top_n: Número de resultados

        Returns:
            Lista de (palabra, similitud)
        """
        vec1 = self.get_vector(word1)
        vec2 = self.get_vector(word2)
        vec3 = self.get_vector(word3)

        if None in (vec1, vec2, vec3):
            return []

        # word3 + (word2 - word1) = ?
        target_vec = vec3 + (vec2 - vec1)

        similarities = []
        exclude = {word1.lower(), word2.lower(), word3.lower()}

        for word, vec in self.word_vectors.items():
            if word not in exclude:
                sim = self._cosine_similarity(target_vec, vec)
                similarities.append((word, sim))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_n]

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calcular similitud coseno entre dos vectores"""
        dot = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot / (norm1 * norm2))

    def __contains__(self, word: str) -> bool:
        """Verificar si una palabra está en el vocabulario"""
        return word.lower() in self.word_vectors

    def __len__(self) -> int:
        """Tamaño del vocabulario"""
        return len(self.word_vectors)


# Instancia global para uso rápido
_embeddings_instance: Optional[WordEmbeddings] = None


def get_embeddings() -> WordEmbeddings:
    """Obtener instancia global de embeddings"""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = WordEmbeddings()
    return _embeddings_instance


def load_default_model():
    """Cargar modelo por defecto (español)"""
    global _embeddings_instance

    # Buscar modelos en ubicaciones comunes
    possible_paths = [
        'data/word_vectors/cc.es.300.bin',      # fastText español
        'data/word_vectors/glove-sbwc.i25.vec', # GloVe español
        'data/word_vectors/SBW-vectors-300-min5.bin'  # Word2Vec español
    ]

    for path in possible_paths:
        if os.path.exists(path):
            model_type = 'fasttext' if 'fasttext' in path or path.endswith('.bin') else 'glove'
            _embeddings_instance = WordEmbeddings(path, model_type)
            return _embeddings_instance

    logger.warning("No se encontró modelo de embeddings. Descarga uno primero.")
    return None
