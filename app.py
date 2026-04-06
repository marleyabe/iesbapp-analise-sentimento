import os

import matplotlib.pyplot as plt
import nltk
import pandas as pd
import plotly.express as px
import streamlit as st
from scipy import stats
from wordcloud import WordCloud

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

CSV_PATH = os.path.join(os.path.dirname(__file__), "reviews_analyzed.csv")

CORES_SENTIMENTO = {"Negativo": "#ef4444", "Neutro": "#a3a3a3", "Positivo": "#22c55e"}
STOPWORDS_PT = set(stopwords.words("portuguese"))
STOPWORDS_CUSTOM = {"app", "gov", "br", "aplicativo", "é", "ta", "tá", "pra", "pro", "muito", "mais", "nan"}

st.set_page_config(
    page_title="Análise de Sentimento — gov.br",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
    .report-header {
        background: linear-gradient(135deg, #1e3a5f 0%, #2563eb 100%);
        color: white;
        padding: 2.5rem 2rem 2rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
    }
    .report-header h1 { color: white; margin: 0; font-size: 2rem; }
    .report-header p  { color: #cbd5e1; margin: 0.4rem 0 0 0; font-size: 1rem; }

    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #1e3a5f;
        border-left: 4px solid #2563eb;
        padding-left: 0.75rem;
        margin: 2.5rem 0 1rem 0;
    }
    .section-divider {
        border: none;
        border-top: 1px solid #e2e8f0;
        margin: 2rem 0;
    }
    .report-footer {
        text-align: center;
        color: #94a3b8;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e2e8f0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def carregar_dados() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, parse_dates=["at"])
    df["sentiment_label"] = df["sentiment"].map({-1: "Negativo", 0: "Neutro", 1: "Positivo"})
    df["score"] = df["score"].astype(int)
    return df


df = carregar_dados()

# ── Cabeçalho ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="report-header">
  <h1>📊 Análise de Sentimento — gov.br</h1>
  <p>Avaliações coletadas da Google Play Store · Classificação por BERTimbau (spaCy + pysentimiento)</p>
  <p style="margin-top: 0.6rem; font-size: 0.85rem; color: #93c5fd;">Amostra de 16.591 avaliações extraída de 719.686 — amostragem estratificada proporcional por nota, calculada para 99% de confiança e 1% de margem de erro.</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SEÇÃO 1 — VISÃO GERAL
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">1. Visão Geral</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total de avaliações", f"{len(df):,}".replace(",", "."))
col2.metric("Nota média", f"{df['score'].mean():.2f} / 5")
col3.metric("Avaliação mais recente", df["at"].max().strftime("%d/%m/%Y"))
col4.metric("Palavras por avaliação (mediana)", int(df["word_count"].median()))

col_bar, col_donut = st.columns([3, 2])

with col_bar:
    contagem = df["score"].value_counts().sort_index().reset_index()
    contagem.columns = ["Estrelas", "Quantidade"]
    contagem["Pct"] = (contagem["Quantidade"] / contagem["Quantidade"].sum() * 100).round(1)
    fig_bar = px.bar(
        contagem, x="Estrelas", y="Quantidade",
        text=contagem["Pct"].apply(lambda x: f"{x}%"),
        color="Estrelas",
        color_continuous_scale=["#ef4444", "#f97316", "#eab308", "#84cc16", "#22c55e"],
        labels={"Estrelas": "Nota", "Quantidade": "Avaliações"},
        title="Distribuição de notas",
    )
    fig_bar.update_traces(textposition="outside")
    fig_bar.update_layout(showlegend=False, coloraxis_showscale=False, title_font_size=14)
    st.plotly_chart(fig_bar, use_container_width=True)

with col_donut:
    fig_donut = px.pie(
        contagem, names="Estrelas", values="Quantidade",
        hole=0.55,
        color="Estrelas",
        color_discrete_sequence=["#ef4444", "#f97316", "#eab308", "#84cc16", "#22c55e"],
        title="Proporção por nota",
    )
    fig_donut.update_traces(textinfo="percent+label")
    fig_donut.update_layout(showlegend=False, title_font_size=14)
    st.plotly_chart(fig_donut, use_container_width=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SEÇÃO 2 — CORRELAÇÃO PALAVRAS × ESTRELAS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">2. Correlação: Quantidade de Palavras × Nota</div>', unsafe_allow_html=True)

corr, pvalue = stats.spearmanr(df["word_count"], df["score"])

forca = (
    "negligível" if abs(corr) < 0.1
    else "fraca" if abs(corr) < 0.3
    else "moderada" if abs(corr) < 0.5
    else "forte"
)
direcao = "positiva" if corr >= 0 else "negativa"

col_r, col_p, col_n = st.columns(3)
col_r.metric("Correlação de Spearman (r)", f"{corr:.4f}")
col_p.metric("p-value", f"{pvalue:.2e}")
col_n.metric("Interpretação", f"{forca.capitalize()} {direcao}")

col_scatter, col_box = st.columns(2)

with col_scatter:
    amostra = df.sample(min(2000, len(df)), random_state=42)
    fig_scatter = px.scatter(
        amostra, x="word_count", y="score",
        opacity=0.35,
        trendline="ols",
        labels={"word_count": "Número de palavras", "score": "Nota (estrelas)"},
        color_discrete_sequence=["#2563eb"],
        title="Dispersão com linha de tendência",
    )
    fig_scatter.update_layout(title_font_size=14)
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_box:
    fig_box = px.box(
        df, x="score", y="word_count",
        labels={"score": "Nota (estrelas)", "word_count": "Número de palavras"},
        color="score",
        color_discrete_sequence=["#ef4444", "#f97316", "#eab308", "#84cc16", "#22c55e"],
        title="Distribuição por nota",
    )
    fig_box.update_layout(showlegend=False, title_font_size=14)
    st.plotly_chart(fig_box, use_container_width=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SEÇÃO 3 — NUVEM DE PALAVRAS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">3. Nuvem de Palavras</div>', unsafe_allow_html=True)

@st.cache_data
def gerar_wordcloud(texto: str):
    return WordCloud(
        width=1400, height=600,
        background_color="white",
        stopwords=STOPWORDS_PT | STOPWORDS_CUSTOM,
        colormap="Blues",
        max_words=150,
        collocations=False,
    ).generate(texto)

texto_completo = " ".join(df["content"].dropna().astype(str))
wc = gerar_wordcloud(texto_completo)
fig_wc, ax = plt.subplots(figsize=(16, 6))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
plt.tight_layout(pad=0)
st.pyplot(fig_wc, use_container_width=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SEÇÃO 4 — ANÁLISE DE SENTIMENTOS
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">4. Análise de Sentimentos</div>', unsafe_allow_html=True)

counts = df["sentiment"].value_counts()
pct_pos = counts.get(1, 0) / len(df) * 100
pct_neg = counts.get(-1, 0) / len(df) * 100
pct_neu = counts.get(0, 0) / len(df) * 100

col1, col2, col3, col4 = st.columns(4)
col1.metric("Positivos", f"{counts.get(1, 0):,}".replace(",", "."))
col2.metric("Neutros", f"{counts.get(0, 0):,}".replace(",", "."))
col3.metric("Negativos", f"{counts.get(-1, 0):,}".replace(",", "."))
col4.metric("Confiança média", f"{df['confidence'].mean():.2%}")

col_dist, col_conf = st.columns(2)

with col_dist:
    dist = df["sentiment_label"].value_counts().reindex(["Negativo", "Neutro", "Positivo"]).reset_index()
    dist.columns = ["Sentimento", "Quantidade"]
    dist["Pct"] = (dist["Quantidade"] / dist["Quantidade"].sum() * 100).round(1)
    fig_dist = px.bar(
        dist, x="Sentimento", y="Quantidade",
        text=dist["Pct"].apply(lambda x: f"{x}%"),
        color="Sentimento",
        color_discrete_map=CORES_SENTIMENTO,
        title="Distribuição por classe",
    )
    fig_dist.update_traces(textposition="outside")
    fig_dist.update_layout(showlegend=False, title_font_size=14)
    st.plotly_chart(fig_dist, use_container_width=True)

with col_conf:
    fig_conf = px.histogram(
        df, x="confidence", color="sentiment_label",
        barmode="overlay", opacity=0.7, nbins=40,
        labels={"confidence": "Confiança do modelo", "sentiment_label": "Sentimento", "count": "Avaliações"},
        color_discrete_map=CORES_SENTIMENTO,
        title="Distribuição de confiança por classe",
    )
    fig_conf.update_layout(title_font_size=14, legend_title_text="Sentimento")
    st.plotly_chart(fig_conf, use_container_width=True)

heatmap_data = (
    df.groupby(["score", "sentiment_label"])
    .size()
    .reset_index(name="Quantidade")
)
fig_heat = px.bar(
    heatmap_data, x="score", y="Quantidade",
    color="sentiment_label",
    barmode="stack",
    labels={"score": "Nota (estrelas)", "sentiment_label": "Sentimento", "Quantidade": "Avaliações"},
    color_discrete_map=CORES_SENTIMENTO,
    title="Sentimento por nota — composição",
    category_orders={"sentiment_label": ["Negativo", "Neutro", "Positivo"]},
)
fig_heat.update_layout(title_font_size=14, legend_title_text="Sentimento")
st.plotly_chart(fig_heat, use_container_width=True)

st.markdown('<hr class="section-divider">', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# SEÇÃO 5 — TABELA DE AVALIAÇÕES
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<div class="section-title">5. Avaliações</div>', unsafe_allow_html=True)

PAGINA = 50

col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    notas_opcoes = ["Todas"] + [str(i) for i in sorted(df["score"].unique())]
    filtro_nota = st.selectbox("Nota", notas_opcoes)
with col_f2:
    filtro_sent = st.selectbox("Sentimento", ["Todos", "Positivo", "Neutro", "Negativo"])
with col_f3:
    busca = st.text_input("Buscar no texto", placeholder="palavra-chave...")

df_tabela = df.copy()
if filtro_nota != "Todas":
    df_tabela = df_tabela[df_tabela["score"] == int(filtro_nota)]
if filtro_sent != "Todos":
    df_tabela = df_tabela[df_tabela["sentiment_label"] == filtro_sent]
if busca.strip():
    df_tabela = df_tabela[df_tabela["content"].str.contains(busca.strip(), case=False, na=False)]

total_filtrado = len(df_tabela)
st.caption(f"{total_filtrado:,} avaliações encontradas".replace(",", "."))

if "tabela_linhas" not in st.session_state:
    st.session_state.tabela_linhas = PAGINA

chave_filtro = (filtro_nota, filtro_sent, busca)
if st.session_state.get("_ultimo_filtro") != chave_filtro:
    st.session_state.tabela_linhas = PAGINA
    st.session_state["_ultimo_filtro"] = chave_filtro

n_exibir = min(st.session_state.tabela_linhas, total_filtrado)

df_exibir = (
    df_tabela[["at", "score", "sentiment_label", "confidence", "word_count", "content"]]
    .sort_values("at", ascending=False)
    .head(n_exibir)
    .rename(columns={
        "at": "Data",
        "score": "Nota",
        "sentiment_label": "Sentimento",
        "confidence": "Confiança",
        "word_count": "Palavras",
        "content": "Avaliação",
    })
)
df_exibir["Data"] = df_exibir["Data"].dt.strftime("%d/%m/%Y")
df_exibir["Confiança"] = df_exibir["Confiança"].apply(lambda x: f"{x:.1%}")

st.dataframe(df_exibir, use_container_width=True, hide_index=True)

if n_exibir < total_filtrado:
    restam = total_filtrado - n_exibir
    if st.button(f"Carregar mais {min(PAGINA, restam)} avaliações ({restam} restantes)"):
        st.session_state.tabela_linhas += PAGINA
        st.rerun()
else:
    st.caption("Todas as avaliações filtradas foram exibidas.")

st.markdown(
    '<div class="report-footer">Análise gerada com google-play-scraper · spaCy · pysentimiento · Streamlit</div>',
    unsafe_allow_html=True,
)
