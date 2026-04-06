"""
Coleta avaliações do app na Play Store e salva em data/reviews.csv.
Se o arquivo já existir, o scraping é ignorado (cache).

Estratégia de coleta rápida:
  - Limita a MAX_REVIEWS avaliações (bem acima do SAMPLE_SIZE da análise)
  - Remove o sleep entre requisições
  - Coleta em paralelo por ordem de classificação (mais relevantes + mais recentes)
    para maximizar diversidade dentro do limite
"""

import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from google_play_scraper import Sort, reviews
from google_play_scraper import app as app_info

APP_ID = "br.gov.meugovbr"
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
REVIEWS_PATH = os.path.join(DATA_DIR, "reviews.csv")

# Quantas reviews coletar no total (5× o SAMPLE_SIZE da análise é suficiente)
MAX_REVIEWS = 50_000
# Quantas reviews buscar por requisição (máximo suportado pela API)
BATCH_SIZE = 200


def coletar_por_ordem(app_id: str, sort: Sort, limite: int) -> list[dict]:
    """Coleta até `limite` reviews de uma ordenação específica."""
    resultado = []
    token = None
    while len(resultado) < limite:
        faltam = limite - len(resultado)
        count = min(BATCH_SIZE, faltam)
        lote, token = reviews(
            app_id,
            lang="pt",
            country="br",
            sort=sort,
            count=count,
            continuation_token=token,
        )
        if not lote:
            break
        resultado.extend(lote)
        if token is None:
            break
    return resultado


def coletar_reviews(app_id: str) -> pd.DataFrame:
    """Coleta reviews em paralelo por duas ordens de classificação."""
    metade = MAX_REVIEWS // 2
    ordens = [
        (Sort.MOST_RELEVANT, metade),
        (Sort.NEWEST, metade),
    ]

    print(f"Coletando até {MAX_REVIEWS:,} avaliações em paralelo (2 threads)...".replace(",", "."))

    todos = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futuros = {
            executor.submit(coletar_por_ordem, app_id, sort, limite): sort.name
            for sort, limite in ordens
        }
        for futuro in as_completed(futuros):
            nome = futuros[futuro]
            lote = futuro.result()
            print(f"  [{nome}] {len(lote):,} avaliações".replace(",", "."))
            todos.extend(lote)

    df = pd.DataFrame(todos)[["reviewId", "userName", "score", "content", "at", "thumbsUpCount"]]
    df = df.drop_duplicates(subset="reviewId").reset_index(drop=True)
    print(f"  Total único: {len(df):,} avaliações".replace(",", "."))
    return df


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(REVIEWS_PATH):
        print(f"Cache encontrado em '{REVIEWS_PATH}'. Pulando scraping.")
        df = pd.read_csv(REVIEWS_PATH)
        print(f"  {len(df):,} avaliações no cache.".replace(",", "."))
        return df

    print(f"Confirmando app '{APP_ID}'...")
    try:
        info = app_info(APP_ID, lang="pt", country="br")
        print(f"  App: {info['title']} (nota: {info['score']:.1f}, total de avaliações: {info.get('reviews', '?'):,})".replace(",", "."))
    except Exception:
        print("  Aviso: não foi possível confirmar o app.")

    df = coletar_reviews(APP_ID)
    df.to_csv(REVIEWS_PATH, index=False)
    print(f"Avaliações salvas em '{REVIEWS_PATH}'.")
    return df


if __name__ == "__main__":
    main()
