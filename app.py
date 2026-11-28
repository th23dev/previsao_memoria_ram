from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


SERIES = {
    "DDR4 (Keepa)": "DDR4",
    "DDR5 (Keepa)": "DDR5",
    "DDR3 (Keepa)": "DDR3",
    "DRAM cheapest (Keepa)": "Menor preço entre gerações",
}
GERACOES = ["DDR3 (Keepa)", "DDR4 (Keepa)", "DDR5 (Keepa)"]
PAGINAS = (
    "Visão geral",
    "Carregar dados",
    "Histórico de preços",
    "Comparar gerações",
    "Avaliação do modelo",
    "Previsões futuras",
)
JANELA = 6
MESES_TESTE = 12
UNIDADE = "US$/GB"


def carregar_dados(arquivo):
    if Path(arquivo.name).suffix.lower() == ".xlsx":
        dados = pd.read_excel(arquivo, sheet_name="DRAM_2020_2026")
    else:
        dados = pd.read_csv(arquivo, sep=None, engine="python", encoding="utf-8-sig")

    dados.columns = dados.columns.str.strip()
    if not {"date", "series", "metric", "value", "unit"}.issubset(dados.columns):
        raise ValueError("Use as colunas date, series, metric, value e unit.")

    dados = dados.loc[dados["metric"].eq("usd_per_gb") & dados["unit"].eq("USD/GB")].copy()
    if not dados["series"].isin(SERIES).any():
        raise ValueError("A base precisa incluir uma série Keepa de preços em USD/GB.")

    datas = pd.to_datetime(dados["date"], format="ISO8601", errors="coerce")
    faltantes = datas.isna()
    datas.loc[faltantes] = pd.to_datetime(
        dados.loc[faltantes, "date"], format="%d/%m/%Y", errors="coerce"
    )
    dados["Mes"] = datas.dt.to_period("M").dt.to_timestamp()
    dados["Preco"] = pd.to_numeric(
        dados["value"].astype(str).str.strip().str.replace(",", ".", regex=False),
        errors="coerce",
    )
    if dados["Mes"].isna().any() or not (np.isfinite(dados["Preco"]) & dados["Preco"].gt(0)).all():
        raise ValueError("Os registros em USD/GB precisam de datas válidas e preços positivos.")

    return dados.sort_values("Mes").reset_index(drop=True)


def validar_serie(df):
    meses = df["Mes"].dt.to_period("M")
    if len(meses) < 25:
        raise ValueError("A previsão exige pelo menos 25 meses de histórico.")
    if meses.duplicated().any():
        raise ValueError("A série deve conter apenas um preço por mês.")
    if len(pd.period_range(meses.iloc[0], meses.iloc[-1], freq="M")) != len(meses):
        raise ValueError("A previsão exige meses consecutivos.")


def preparar_dados(df):
    validar_serie(df)
    log_precos = np.log(df["Preco"].to_numpy())
    janelas = np.lib.stride_tricks.sliding_window_view(log_precos, JANELA + 1)
    return janelas[:, :-1], janelas[:, -1]


def avaliar_modelo(df):
    X, y = preparar_dados(df)
    modelo = LinearRegression().fit(X[:-MESES_TESTE], y[:-MESES_TESTE])
    observado = df["Preco"].tail(MESES_TESTE).to_numpy()
    previsto = np.exp(modelo.predict(X[-MESES_TESTE:]))
    return df.tail(MESES_TESTE).assign(Previsto=previsto), (
        mean_absolute_error(observado, previsto),
        np.sqrt(mean_squared_error(observado, previsto)),
    )


def prever_precos(df, meses):
    X, y = preparar_dados(df)
    modelo = LinearRegression().fit(X, y)
    janela = np.log(df["Preco"].tail(JANELA).to_numpy())
    previsoes = []
    for _ in range(meses):
        previsto = modelo.predict(janela.reshape(1, -1))[0]
        previsoes.append(previsto)
        janela = np.append(janela[1:], previsto)

    with np.errstate(over="ignore", under="ignore"):
        precos = np.exp(previsoes)
    if not (np.isfinite(precos) & (precos > 0)).all():
        raise ValueError("A projeção ficou fora da faixa numérica. Reduza o horizonte.")

    datas = pd.date_range(df["Mes"].iloc[-1] + pd.offsets.MonthBegin(), periods=meses, freq="MS")
    return pd.DataFrame({"Mes": datas, "Preco_Previsto_USD_por_GB": precos})


def moeda(valor):
    return f"US$ {valor:.2f}/GB".replace(".", ",")


def mostrar_indicadores(indicadores):
    cartoes = "".join(
        '<div class="indicator">'
        f'<span class="indicator-label">{rotulo}</span><strong class="indicator-value">{valor}</strong></div>'
        for rotulo, valor in indicadores
    )
    st.html(f'<div class="indicator-grid">{cartoes}</div>')


def mostrar_grafico(fig, altura=400):
    fig.update_layout(
        height=altura,
        paper_bgcolor="#353537",
        plot_bgcolor="#353537",
        font=dict(color="#e6e6e8"),
        colorway=fig.layout.colorway or ["#16ced6", "#e9a7f4"],
        margin=dict(l=12, r=16, t=52 if fig.layout.title.text else 16, b=12),
        hoverlabel=dict(bgcolor="#27272c", font_color="#fff"),
    )
    fig.update_xaxes(gridcolor="#49494c", zerolinecolor="#66666b")
    fig.update_yaxes(gridcolor="#49494c", zerolinecolor="#66666b")
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def abrir_pagina(destino):
    st.session_state["pagina"] = destino


def adicionar_precos(fig, datas, precos, nome, tracejado=False):
    fig.add_scatter(
        x=datas,
        y=precos,
        mode="lines+markers",
        name=nome,
        line=dict(dash="dash") if tracejado else None,
        hovertemplate="%{x|%m/%Y}<br>%{y:.2f} US$/GB",
    )
    fig.update_layout(xaxis_title="Mês", yaxis_title=UNIDADE, hovermode="x unified")


def tabela_precos(df, colunas):
    tabela = df[list(colunas)].rename(columns=colunas)
    tabela["Mês"] = tabela["Mês"].dt.strftime("%m/%Y")
    st.dataframe(tabela, hide_index=True, width="stretch")


def comparar_geracoes(dados):
    registros = dados.loc[dados["series"].isin(GERACOES)]
    if registros.empty:
        st.info("Importe uma série individual de DDR3, DDR4 ou DDR5 para comparar os preços.")
        return

    mensal = registros.pivot_table(index="Mes", columns="series", values="Preco", aggfunc="min")
    meses = pd.date_range(mensal.index.min(), mensal.index.max(), freq="MS")
    mensal = mensal.reindex(meses)
    if len(meses) > 1:
        coluna_inicio, coluna_fim = st.columns(2)
        inicio = coluna_inicio.selectbox(
            "De", meses.tolist(), format_func=lambda mes: mes.strftime("%m/%Y"),
        )
        meses_finais = meses[meses >= inicio]
        fim = coluna_fim.selectbox(
            "Até", meses_finais.tolist(), index=len(meses_finais) - 1,
            format_func=lambda mes: mes.strftime("%m/%Y"),
        )
        mensal = mensal.loc[inicio:fim]

    com_preco = mensal.dropna(how="all")
    if com_preco.empty:
        st.info("O período selecionado está sem preços registrados.")
        return

    st.caption("Preços mensais da Keepa. Quando há mais de um registro para a mesma geração no mês, o gráfico usa o menor preço.")
    fig = go.Figure()
    for geracao in GERACOES:
        if geracao in mensal and mensal[geracao].notna().any():
            adicionar_precos(fig, mensal.index, mensal[geracao], SERIES[geracao])
    fig.update_layout(colorway=["#16ced6", "#e9a7f4", "#ffc46b"])
    mostrar_grafico(fig)

    ultimo_mes = com_preco.index[-1]
    precos = com_preco.iloc[-1].dropna().sort_values()
    menor_preco = precos.iloc[0]
    faltantes = [SERIES[nome] for nome in GERACOES if nome not in precos.index]
    st.subheader(f"Preços em {ultimo_mes:%m/%Y}")
    if faltantes:
        st.caption(f"Sem preço registrado neste mês para {', '.join(faltantes)}.")

    melhores = ", ".join(SERIES[nome] for nome in precos.index[precos.eq(menor_preco)])
    st.write(f"Menor preço no mês: {melhores} ({moeda(menor_preco)}).")
    resumo = pd.DataFrame({
        "Geração": [SERIES[nome] for nome in precos.index],
        "Preço (US$/GB)": precos.to_numpy(),
        "Diferença para o menor (US$/GB)": (precos - menor_preco).to_numpy(),
    })
    st.dataframe(
        resumo, hide_index=True, width="stretch",
        column_config={
            coluna: st.column_config.NumberColumn(format="%.2f")
            for coluna in resumo.columns[1:]
        },
    )


def mostrar_momento_de_compra(historico, melhor):
    ultimo = historico.iloc[-1]
    preco_observado = ultimo["Preco"]
    preco_alvo = melhor["Preco_Previsto_USD_por_GB"]
    mes_alvo = melhor["Mes"]
    economia = 100 * (1 - preco_alvo / preco_observado)
    percentual = f"{economia:.1f}%".replace(".", ",")

    if round(economia, 1) > 0:
        titulo = f"Melhor mês previsto para comprar: {mes_alvo:%m/%Y}"
        detalhe = f"{percentual} abaixo do último preço registrado"
        destaque = "compra-economia"
    else:
        titulo = "Pouca ou nenhuma economia ao esperar"
        detalhe = f"Use {moeda(preco_observado)} como referência para comparar ofertas"
        destaque = ""

    st.subheader("Quando comprar?")
    st.html(f"""
        <div class="compra {destaque}">
            <div class="compra-resumo">
                <strong>{titulo}</strong>
                <p>{detalhe}</p>
            </div>
            <dl class="compra-alvo">
                <dt>Menor preço previsto</dt>
                <dd>{moeda(preco_alvo)}</dd>
            </dl>
        </div>
    """)
    mostrar_indicadores([
        (f"Último registro ({ultimo['Mes']:%m/%Y})", moeda(preco_observado)),
        (f"Menor preço previsto ({mes_alvo:%m/%Y})", moeda(preco_alvo)),
        ("Menor preço nos últimos 12 meses", moeda(historico["Preco"].tail(12).min())),
    ])


def limpar_dados():
    st.session_state["dados"] = None
    st.session_state["previsoes"] = None
    st.session_state["pagina"] = "Carregar dados"
    st.session_state["versao_upload"] += 1


st.set_page_config(page_title="Previsão de preços de RAM", layout="wide")
st.html(Path(__file__).with_name("dashboard.css"))
st.session_state.setdefault("dados", None)
st.session_state.setdefault("versao_upload", 0)

dados = st.session_state["dados"]
opcoes = [nome for nome in SERIES if dados is not None and dados["series"].eq(nome).any()]
pagina = st.session_state.setdefault("pagina", "Carregar dados")

with st.sidebar:
    st.html('<div class="brand">Preços de RAM</div>')
    st.divider()
    with st.container(key="menu-lateral"):
        for destino in PAGINAS:
            st.button(
                destino, key=f"nav-{destino}", width="stretch",
                type="primary" if pagina == destino else "tertiary",
                on_click=abrir_pagina, args=(destino,),
            )
    serie = None
    if opcoes and pagina != "Comparar gerações":
        serie = st.selectbox("Série de preços", opcoes, format_func=SERIES.__getitem__)

with st.container(key="painel"):
    if pagina == "Carregar dados":
        st.title(pagina)
        with st.container(key="cartao-arquivo"):
            st.subheader("Importar histórico")
            st.write("Envie um Excel com a aba DRAM_2020_2026 ou um CSV com as colunas date, series, metric, value e unit.")
            versao_upload = st.session_state["versao_upload"]
            arquivo = st.file_uploader(
                "Selecione um arquivo", type=["xlsx", "csv"], key=f"upload-{versao_upload}",
            )
            importar = st.button("Importar arquivo", disabled=arquivo is None)
            if dados is not None:
                st.button("Limpar dados", on_click=limpar_dados)

        if importar:
            try:
                st.session_state["dados"] = carregar_dados(arquivo)
                st.session_state["previsoes"] = None
                st.rerun()
            except (OSError, ValueError, TypeError, BadZipFile) as erro:
                st.error(f"Erro ao importar o histórico. {erro}")

        if dados is not None:
            with st.container(key="cartao-tabela"):
                st.subheader("Registros importados")
                st.dataframe(dados.drop(columns=["Mes", "Preco"]), hide_index=True, width="stretch")
        st.stop()

    st.title("Painel de preços de RAM" if pagina == "Visão geral" else pagina)
    if pagina == "Comparar gerações" and dados is not None:
        comparar_geracoes(dados)
        st.stop()

    if serie is None:
        st.warning("Carregue uma base de preços para continuar.")
        st.button("Carregar dados", on_click=abrir_pagina, args=("Carregar dados",))
        st.stop()

    df = dados.loc[dados["series"].eq(serie), ["Mes", "Preco"]]
    ultimo_mes = df["Mes"].iloc[-1]
    st.caption(f"{SERIES[serie]} (Keepa), de {df['Mes'].iloc[0]:%m/%Y} a {ultimo_mes:%m/%Y}")

    if pagina in {"Visão geral", "Histórico de preços"}:
        mostrar_indicadores([
            (f"Último preço · {ultimo_mes:%m/%Y}", moeda(df["Preco"].iloc[-1])),
            ("Preço médio", moeda(df["Preco"].mean())),
            ("Maior preço", moeda(df["Preco"].max())),
            ("Meses observados", df["Mes"].nunique()),
        ])
        with st.container(key="evolucao"):
            st.subheader("Evolução dos preços")
            fig = go.Figure()
            adicionar_precos(fig, df["Mes"], df["Preco"], "Preço observado")
            mostrar_grafico(fig)

        with st.container(key="cartao-tabela"):
            st.subheader("Preços mensais" if pagina == "Histórico de preços" else "Preços recentes")
            historico = df if pagina == "Histórico de preços" else df.tail(6)
            tabela_precos(historico.iloc[::-1], {"Mes": "Mês", "Preco": UNIDADE})

        if pagina == "Visão geral":
            st.button("Abrir previsões", on_click=abrir_pagina, args=("Previsões futuras",))
        st.stop()

    try:
        validar_serie(df)
    except ValueError as erro:
        st.warning(str(erro))
        st.stop()

    if pagina == "Avaliação do modelo":
        st.subheader("Regressão linear")
        st.write("O modelo usa o logaritmo dos preços dos seis meses anteriores para estimar o preço do mês seguinte.")
        st.caption("A avaliação reserva os últimos 12 meses. Cada estimativa usa os seis preços observados anteriores.")
        if st.button("Treinar e avaliar", key="avaliar"):
            try:
                comparacao, (mae, rmse) = avaliar_modelo(df)
            except ValueError as erro:
                st.error(f"Não foi possível avaliar o modelo. {erro}")
                st.stop()
            mostrar_indicadores([
                ("Erro médio absoluto (MAE)", moeda(mae)),
                ("Raiz do erro quadrático médio (RMSE)", moeda(rmse)),
            ])
            fig = go.Figure()
            adicionar_precos(fig, comparacao["Mes"], comparacao["Preco"], "Observado")
            adicionar_precos(fig, comparacao["Mes"], comparacao["Previsto"], "Previsto", tracejado=True)
            mostrar_grafico(fig)
            comparacao["Erro"] = comparacao["Previsto"] - comparacao["Preco"]
            tabela_precos(comparacao, {
                "Mes": "Mês", "Preco": "Observado (US$/GB)",
                "Previsto": "Previsto (US$/GB)", "Erro": "Erro (US$/GB)",
            })

    if pagina == "Previsões futuras":
        st.write(f"Último mês com dados: {ultimo_mes:%m/%Y}.")
        meses = st.number_input("Meses a prever", min_value=1, max_value=36, value=6)
        if st.button("Gerar previsão", key="gerar"):
            try:
                st.session_state["previsoes"] = (serie, meses, prever_precos(df, meses))
            except ValueError as erro:
                st.error(str(erro))
                st.stop()

        previsao = st.session_state.get("previsoes")
        if previsao is not None and previsao[:2] == (serie, meses):
            resultado = previsao[2]
            precos_previstos = resultado["Preco_Previsto_USD_por_GB"]
            melhor = resultado.loc[precos_previstos.idxmin()]
            mostrar_momento_de_compra(df, melhor)
            st.subheader("Histórico e projeção")
            fig = go.Figure()
            historico = df.tail(24)
            adicionar_precos(fig, historico["Mes"], historico["Preco"], "Histórico")
            adicionar_precos(
                fig, [ultimo_mes, *resultado["Mes"]],
                [df["Preco"].iloc[-1], *resultado["Preco_Previsto_USD_por_GB"]],
                "Previsão", tracejado=True,
            )
            fig.add_scatter(
                x=[melhor["Mes"]], y=[melhor["Preco_Previsto_USD_por_GB"]],
                mode="markers", name="Menor preço previsto",
                marker=dict(symbol="diamond", size=13, color="#ffc46b", line=dict(color="#353537", width=2)),
                hovertemplate="%{y:.2f} US$/GB",
            )
            fig.update_xaxes(tickformat="%m/%Y")
            mostrar_grafico(fig)
            tabela_precos(resultado, {"Mes": "Mês", "Preco_Previsto_USD_por_GB": "Previsto (US$/GB)"})
            st.download_button(
                "Baixar previsões em CSV",
                data=resultado.assign(Serie=serie).to_csv(index=False, float_format="%.6f"),
                file_name="previsao_preco_ram.csv",
                mime="text/csv",
            )
