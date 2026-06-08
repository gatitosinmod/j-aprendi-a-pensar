# 🧠 Diccionario Neuronal de Ideas

Sistema que encuentra relaciones semánticas entre palabras usando embeddings de palabras (Word2Vec, GloVe, fastText).

## Características

- ✅ Buscar palabras similares/relacionadas
- ✅ Encontrar sinónimos y antónimos
- ✅ Resolver analogías (rey:hombre :: reina:?)
- ✅ Calcular similitud entre palabras
- ✅ API REST con FastAPI
- ✅ Frontend con visualización de relaciones

## Instalación

```bash
# Backend
cd backend
pip install -r requirements.txt

# Descargar modelo de embeddings (español)
python models/download_models.py

# Iniciar API
uvicorn api.app:app --reload

# Frontend
cd ../frontend
npm install
npm run dev
```

## Uso de la API

### Palabras relacionadas
```bash
curl -X POST http://localhost:8000/related \
  -H "Content-Type: application/json" \
  -d '{"word": "amor", "top_n": 10}'
```

### Analogías
```bash
curl -X POST http://localhost:8000/analogy \
  -H "Content-Type: application/json" \
  -d '{"word1": "rey", "word2": "hombre", "word3": "reina"}'
```

### Similitud
```bash
curl -X POST http://localhost:8000/similarity \
  -H "Content-Type: application/json" \
  -d '{"word1": "feliz", "word2": "contento"}'
```

## Cómo funciona

1. **Embeddings**: Cada palabra se representa como un vector de 300 números
2. **Similitud coseno**: Medimos qué tan "cercanos" están dos vectores
3. **Analogías**: Usamos aritmética de vectores (rey - hombre + mujer = reina)

## Modelos soportados

- **fastText español**: cc.es.300.bin (7.5GB)
- **GloVe español**: glove-sbwc.i25.vec (1.5GB)
- **Word2Vec español**: SBW-vectors-300-min5.bin (3GB)

## Tecnologías

- **Backend**: Python, FastAPI, gensim, numpy
- **Frontend**: React, D3.js (visualización)
- **NLP**: Word2Vec, GloVe, fastText
