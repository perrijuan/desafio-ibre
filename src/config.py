"""Configuracoes centrais, caminhos e constantes do pipeline."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DADOS_DIR = ROOT_DIR / "dados"
INDICE_DIR = ROOT_DIR / "indice"
RESULTADOS_DIR = ROOT_DIR / "resultados"

ARQUIVO_BRUTO = DADOS_DIR / "noticias_brutas.json"
ARQUIVO_LIMPO = DADOS_DIR / "noticias_limpas.json"
ARQUIVO_PREVISOES = ROOT_DIR / "previsoes.csv"

INDICE_FAISS = INDICE_DIR / "noticias.faiss"
METADADOS_INDICE = INDICE_DIR / "metadados.json"
EMBEDDINGS_CACHE = INDICE_DIR / "embeddings_e5.npz"

MODELO_EMBEDDING = "intfloat/multilingual-e5-small"
REVISAO_EMBEDDING = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
DIMENSAO_EMBEDDING = 384

MIN_CHARS_TEXTO_CURTO = 30
SEMENTE_PADRAO = 42

CONSULTAS_OFICIAIS = [
    "déficit fiscal e endividamento do governo",
    "queda da atividade industrial",
    "valorização do dólar e impacto nas exportações",
]

CONSULTA_PROPRIA = "aumento do preço da gasolina"

CONSULTAS_PADRAO = CONSULTAS_OFICIAIS + [CONSULTA_PROPRIA]

# Lista enxuta de stopwords em portugues usada apenas nos modelos lexicais (BM25 / TF-IDF de palavras).
# Nunca removemos stopwords antes do modelo transformer (E5).
STOPWORDS_PT = frozenset({
    "a", "à", "ao", "aos", "aquela", "aquelas", "aquele", "aqueles", "aquilo",
    "as", "às", "até", "com", "como", "da", "das", "de", "dela", "delas",
    "dele", "deles", "depois", "do", "dos", "e", "é", "ela", "elas", "ele",
    "eles", "em", "entre", "era", "eram", "essa", "essas", "esse", "esses",
    "esta", "está", "estão", "estas", "estava", "estavam", "este", "estes",
    "eu", "foi", "foram", "há", "isso", "isto", "já", "mais", "mas", "me",
    "mesmo", "na", "nas", "no", "nos", "o", "os", "ou", "para", "pela",
    "pelas", "pelo", "pelos", "por", "qual", "quando", "que", "quem", "se",
    "seja", "sem", "ser", "será", "seu", "seus", "só", "sobre", "sua",
    "suas", "também", "tem", "têm", "ter", "um", "uma", "umas", "uns",
})
