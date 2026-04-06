"""
Análise de sentimento usando spaCy + pysentimiento.

pysentimiento é registrado como componente customizado do pipeline spaCy.
Usa o modelo BERTimbau (BERT para pt-BR) para classificação de sentimento.

Mapeamento de rótulos:
  NEG → -1  (Negativo)
  NEU →  0  (Neutro)
  POS →  1  (Positivo)

Confiança = probabilidade máxima retornada pelo modelo (0–1).

Nota: na primeira execução, o modelo (~450MB) é baixado do HuggingFace.
"""

import os
import pandas as pd
import spacy
from spacy.language import Language
from pysentimiento import create_analyzer

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
REVIEWS_PATH = os.path.join(DATA_DIR, "reviews.csv")
ANALYZED_PATH = os.path.join(DATA_DIR, "reviews_analyzed.csv")

LABEL_MAP = {"NEG": -1, "NEU": 0, "POS": 1}

# Amostragem estratificada por nota (None = todas as avaliações)
SAMPLE_SIZE = 16_590  # 99% confiança, 1% margem de erro, N=719.686

_analyzer = None  # lazy init


def _get_analyzer():
    global _analyzer
    if _analyzer is None:
        _analyzer = create_analyzer(task="sentiment", lang="pt")
    return _analyzer


@Language.component("pysentimiento_sentiment")
def pysentimiento_component(doc):
    """Componente spaCy que usa pysentimiento (BERTimbau) para sentimento pt-BR."""
    result = _get_analyzer().predict(doc.text[:512])  # limite de tokens do BERT
    doc._.set("sentiment_label", result.output)
    doc._.set("sentiment_probas", result.probas)
    return doc


def _registrar_atributos():
    if not spacy.tokens.Doc.has_extension("sentiment_label"):
        spacy.tokens.Doc.set_extension("sentiment_label", default="NEU")
    if not spacy.tokens.Doc.has_extension("sentiment_probas"):
        spacy.tokens.Doc.set_extension("sentiment_probas", default={})


def carregar_nlp():
    _registrar_atributos()
    # Carrega modelo pt para tokenização e lemmatização
    nlp = spacy.load("pt_core_news_sm", disable=["ner", "parser"])
    # Adiciona componente de sentimento como último passo do pipeline
    if "pysentimiento_sentiment" not in nlp.pipe_names:
        nlp.add_pipe("pysentimiento_sentiment", last=True)
    return nlp


def processar(force: bool = False) -> pd.DataFrame:
    if os.path.exists(ANALYZED_PATH) and not force:
        print(f"Análise em cache: '{ANALYZED_PATH}'")
        return pd.read_csv(ANALYZED_PATH)

    if not os.path.exists(REVIEWS_PATH):
        raise FileNotFoundError(
            f"'{REVIEWS_PATH}' não encontrado. Execute scraper.py primeiro."
        )

    df = pd.read_csv(REVIEWS_PATH)
    df = df.dropna(subset=["content"])
    df = df[df["content"].str.strip() != ""].reset_index(drop=True)
    df["word_count"] = df["content"].apply(lambda t: len(str(t).split()))

    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        print(f"Amostragem estratificada: {SAMPLE_SIZE:,} de {len(df):,} avaliações (proporcional por nota)")
        partes = []
        for nota, grupo in df.groupby("score"):
            n = max(1, round(SAMPLE_SIZE * len(grupo) / len(df)))
            partes.append(grupo.sample(n=n, random_state=42))
        df = pd.concat(partes).reset_index(drop=True)
        print(f"  Amostra final: {len(df):,} avaliações")

    print("Carregando pipeline spaCy + pysentimiento...")
    print("(Na primeira execução, ~450MB de modelo serão baixados do HuggingFace)")
    nlp = carregar_nlp()

    print(f"Analisando sentimento de {len(df)} avaliações...")
    labels = []
    confidences = []

    # pysentimiento não é thread-safe via nlp.pipe com batch, então itera sequencialmente
    for i, texto in enumerate(df["content"].astype(str)):
        if i % 200 == 0 and i > 0:
            print(f"  {i}/{len(df)}...")
        doc = nlp(texto[:512])
        raw_label = doc._.sentiment_label
        probas = doc._.sentiment_probas
        label = LABEL_MAP.get(raw_label, 0)
        confidence = round(max(probas.values()) if probas else 0.0, 4)
        labels.append(label)
        confidences.append(confidence)

    df["sentiment"] = labels
    df["confidence"] = confidences

    df.to_csv(ANALYZED_PATH, index=False)
    print(f"Análise salva em '{ANALYZED_PATH}'.")
    return df


if __name__ == "__main__":
    processar(force=True)
