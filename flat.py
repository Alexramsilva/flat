
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go

# ==========================================================
# CONFIGURACION
# ==========================================================

st.set_page_config(
    page_title="Nopal Quant | Flat Price Detector",
    page_icon="📊",
    layout="wide"
)
st.image("NQH.svg", caption="", width=400)

st.markdown("""
<style>
.stApp {
    background-color: #161b22;
    color: #F1F5F9;
}
section[data-testid="stSidebar"] {
    background-color: #244A78;
}
h1, h2, h3 {
    color: #6cb42d;
}
div[data-testid="stMetric"] {
    background: #202938;
    padding: 15px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# UNIVERSO DE ACTIVOS
# ==========================================================

TICKERS = list(dict.fromkeys("""
GAPB.MX SPY GRUMAB.MX NVDA QUBT QTUM VOO HG=F
AVGO ASURB.MX QBTS ^GSPC BTC-USD BABA VISTAA.MX
DANHOS13.MX EDUCA18.MX FIBRAMQ12.MX FIBRAPL14.MX
FIHO12.MX FINN13.MX FMTY14.MX FPLUS16.MX FSHOP13.MX
FUNO11.MX ACCELSAB.MX AGUA.MX ALFAA.MX CADUA.MX
CERAMICB.MX DINEB.MX GCARSOA1.MX SOXL QQQ
GISSAA.MX GMD.MX GMXT.MX HOMEX.MX JAVER.MX KUOB.MX
OMAB.MX ORBIA.MX PASAB.MX PINFRA.MX SITES1A-1.MX
TMMA.MX TRAXIONA.MX VESTA.MX VINTE.MX VOLARA.MX
ALPEKA.MX AUTLANB.MX CEMEXCPO.MX CMOCTEZ.MX
COLLADO.MX CONVERA.MX CYDSASAA.MX GCC.MX
GMEXICOB.MX ICHB.MX LAMOSA.MX MFRISCOA-1.MX
PE&OLES.MX POCHTECB.MX SIMECB.MX TEAKCPO.MX
VITROA.MX AC.MX BIMBOA.MX CHDRAUIB.MX CUERVO.MX
CULTIBAB.MX FEMSAUBD.MX GIGANTE.MX HERDEZ.MX
KIMBERA.MX KOFUBL.MX LACOMERUBC.MX MINSAB.MX
SORIANAB.MX WALMEX.MX BEVIDESB.MX FRAGUAB.MX
LABB.MX MEDICAB.MX AMXB.MX AXTELCPO.MX CABLECPO.MX
CTAXTELA.MX MEGACPO.MX TLEVISACPO.MX ACTINVRB.MX
BBAJIOO.MX BOLSAA.MX CREAL.MX FINAMEXO.MX
FINDEP.MX GBMO.MX GENTERA.MX GFINBURO.MX
GFNORTEO.MX GNP.MX GPROFUT.MX INVEXA.MX
PROCORPB.MX Q.MX RA.MX AGUILASCPO.MX ALSEA.MX
CIDMEGA.MX CIEB.MX CMRB.MX HCITY.MX HOTEL.MX
LIVEPOL1.MX NEMAKA.MX POSADASA.MX RLHA.MX
SPORTS.MX VASCONI.MX ARKB BTCW BTCO BITB HODL
EZBC FBTC BRRR GBTC DEFI IBIT ACWI FAS SPXL
TECL IAU NU MELI META TBBB JPM NFLX IONQ RGTI
PLTR SOFI HOOD FRES.MX MCHI INDA TSM AMD GOOGL
AMZN V MU LITE WDC MRNA STX
""".split()))

# ==========================================================
# SIDEBAR
# ==========================================================

st.sidebar.title("NOPAL QUANT")
st.sidebar.subheader("Flat Price Detector")

period = st.sidebar.selectbox(
    "Periodo histórico",
    ["3mo", "6mo", "1y", "2y", "5y"],
    index=2
)

window = st.sidebar.slider(
    "Ventana de análisis (sesiones)",
    5, 100, 20
)

range_limit = st.sidebar.slider(
    "Rango máximo (%)",
    1.0, 15.0, 5.0, 0.5
)

slope_limit = st.sidebar.slider(
    "Pendiente máxima diaria (%)",
    0.01, 1.0, 0.15, 0.01
)

vol_limit = st.sidebar.slider(
    "Volatilidad diaria máxima (%)",
    0.1, 3.0, 1.0, 0.1
)

batch_size = st.sidebar.slider(
    "Tickers por descarga",
    5, 50, 20
)

# ==========================================================
# DESCARGA DE PRECIOS
# ==========================================================

@st.cache_data(ttl=900, show_spinner=False)
def download_prices(tickers, period, batch_size):

    frames = {}
    errors = []

    for start in range(0, len(tickers), batch_size):

        batch = tickers[start:start + batch_size]

        try:

            data = yf.download(
                batch,
                period=period,
                interval="1d",
                auto_adjust=True,
                group_by="ticker",
                progress=False,
                threads=False,
                timeout=30
            )

            if data.empty:
                errors.extend(batch)
                continue

            for ticker in batch:

                try:

                    if len(batch) == 1:
                        close = data["Close"]

                    elif isinstance(data.columns, pd.MultiIndex):

                        if ticker in data.columns.get_level_values(0):
                            close = data[ticker]["Close"]

                        elif "Close" in data.columns.get_level_values(0):
                            close = data["Close"][ticker]

                        else:
                            raise ValueError("Close no disponible")

                    else:
                        raise ValueError("Formato inesperado")

                    if isinstance(close, pd.DataFrame):
                        close = close.iloc[:, 0]

                    close = pd.to_numeric(
                        close, errors="coerce"
                    ).dropna()

                    if len(close) >= 5:
                        frames[ticker] = close
                    else:
                        errors.append(ticker)

                except Exception:
                    errors.append(ticker)

        except Exception:
            errors.extend(batch)

    prices = pd.DataFrame(frames).sort_index()

    return prices, sorted(set(errors))


# ==========================================================
# INDICADORES
# ==========================================================

def calculate_metrics(series, window):

    s = series.dropna()

    if len(s) < window:
        return None

    x = s.iloc[-window:].values.astype(float)

    mean_price = np.mean(x)

    if not np.isfinite(mean_price) or mean_price <= 0:
        return None

    # Rango porcentual
    price_range = (
        (np.max(x) - np.min(x)) / mean_price
    ) * 100

    # Regresion OLS
    t = np.arange(window)

    slope, intercept = np.polyfit(t, x, 1)

    slope_pct = (
        slope / mean_price
    ) * 100

    # R cuadrada
    predicted = intercept + slope * t

    ss_res = np.sum((x - predicted) ** 2)
    ss_tot = np.sum((x - mean_price) ** 2)

    r2 = (
        1 - ss_res / ss_tot
        if ss_tot > 0 else 0
    )

    # Volatilidad diaria
    returns = pd.Series(x).pct_change().dropna()

    volatility = (
        returns.std() * 100
        if len(returns) > 1 else np.nan
    )

    # Variacion total
    variation = (
        (x[-1] / x[0] - 1) * 100
    )

    return {
        "Precio": x[-1],
        "Rango (%)": price_range,
        "Pendiente (%)": slope_pct,
        "R2": r2,
        "Volatilidad (%)": volatility,
        "Variacion (%)": variation
    }


# ==========================================================
# ANALISIS DE PLANITUD FLEXIBLE
# ==========================================================

def analyze_universe(
    prices,
    window,
    range_limit,
    slope_limit,
    vol_limit
):

    results = []

    for ticker in prices.columns:

        series = prices[ticker].dropna()

        metrics = calculate_metrics(series, window)

        if metrics is None:
            continue

        # Tres condiciones
        condition_range = (
            metrics["Rango (%)"] <= range_limit
        )

        condition_slope = (
            abs(metrics["Pendiente (%)"]) <= slope_limit
        )

        condition_volatility = (
            metrics["Volatilidad (%)"] <= vol_limit
        )

        # Puntuacion
        score = sum([
            condition_range,
            condition_slope,
            condition_volatility
        ])

        # Clasificacion
        if score == 3:
            classification = "MUY PLANO"

        elif score == 2:
            classification = "LATERAL"

        elif score == 1:
            classification = "LATERAL MODERADO"

        else:
            classification = "NO LATERAL"

        metrics["Puntuacion"] = score
        metrics["Estado"] = classification
        metrics["Planitud (%)"] = score / 3 * 100

        # Frecuencia historica de lateralizacion
        rolling_ranges = (
            (
                series.rolling(window).max()
                - series.rolling(window).min()
            ) / series.rolling(window).mean()
        ) * 100

        rolling_slopes = []

        for i in range(window, len(series) + 1):

            values = series.iloc[
                i-window:i
            ].values

            mean_value = np.mean(values)

            if mean_value <= 0:
                rolling_slopes.append(np.nan)
                continue

            slope = np.polyfit(
                np.arange(window),
                values,
                1
            )[0]

            rolling_slopes.append(
                slope / mean_value * 100
            )

        slope_series = pd.Series(
            rolling_slopes,
            index=series.index[window-1:]
        )

        rolling_vol = (
            series.pct_change()
            .rolling(window)
            .std() * 100
        )

        valid = (
            (rolling_ranges <= range_limit)
            & (slope_series.abs() <= slope_limit)
            & (rolling_vol <= vol_limit)
        )

        metrics["Frecuencia plana (%)"] = (
            valid.mean() * 100
        )

        metrics["Ventanas planas"] = int(
            valid.sum()
        )

        metrics["Ticker"] = ticker

        results.append(metrics)

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values(
        ["Puntuacion", "Frecuencia plana (%)"],
        ascending=False
    )


# ==========================================================
# INTERFAZ
# ==========================================================

st.title("Flat Price Detector")

st.caption(
    "Identificacion de activos con comportamiento lateral "
    "mediante indicadores cuantitativos."
)

st.markdown("---")

st.write(
    f"**Universo de analisis: {len(TICKERS)} activos**"
)

if st.button(
    "EJECUTAR ESCANER",
    type="primary",
    use_container_width=True
):

    with st.spinner("Descargando precios historicos..."):

        prices, errors = download_prices(
            TICKERS,
            period,
            batch_size
        )

    if prices.empty:

        st.error(
            "No fue posible descargar precios. "
            "Verifica los simbolos o la conexion."
        )

    else:

        with st.spinner("Calculando indicadores..."):

            results = analyze_universe(
                prices,
                window,
                range_limit,
                slope_limit,
                vol_limit
            )

        if results.empty:

            st.warning("No hay resultados suficientes.")

        else:

            # ==============================================
            # FILTRO
            # ==============================================

            flat_results = results[
                results["Puntuacion"] >= 1
            ]

            very_flat = results[
                results["Estado"] == "MUY PLANO"
            ]

            lateral = results[
                results["Estado"] == "LATERAL"
            ]

            moderate = results[
                results["Estado"] == "LATERAL MODERADO"
            ]

            # ==============================================
            # METRICAS
            # ==============================================

            st.markdown("### Resumen del escaner")

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Descargados",
                len(prices.columns)
            )

            c2.metric(
                "Candidatos laterales",
                len(flat_results)
            )

            c3.metric(
                "Muy planos",
                len(very_flat)
            )

            c4.metric(
                "Errores",
                len(errors)
            )

            st.markdown("---")

            # ==============================================
            # RESULTADOS
            # ==============================================

            st.subheader("Activos candidatos a lateralizacion")

            if not flat_results.empty:

                st.dataframe(
                    flat_results[
                        [
                            "Ticker",
                            "Estado",
                            "Puntuacion",
                            "Planitud (%)",
                            "Precio",
                            "Rango (%)",
                            "Pendiente (%)",
                            "Volatilidad (%)",
                            "R2",
                            "Variacion (%)",
                            "Frecuencia plana (%)"
                        ]
                    ].round(4),
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info(
                    "No se encontraron candidatos laterales."
                )

            # ==============================================
            # CLASIFICACION
            # ==============================================

            st.markdown("---")

            st.subheader("Distribucion de resultados")

            distribution = results[
                "Estado"
            ].value_counts()

            fig_dist = go.Figure(
                go.Bar(
                    x=distribution.index,
                    y=distribution.values,
                    text=distribution.values,
                    textposition="auto"
                )
            )

            fig_dist.update_layout(
                template="plotly_dark",
                title="Clasificacion del universo",
                xaxis_title="Categoria",
                yaxis_title="Numero de activos"
            )

            st.plotly_chart(
                fig_dist,
                use_container_width=True
            )

            # ==============================================
            # ANALISIS INDIVIDUAL
            # ==============================================

            st.markdown("---")

            st.subheader("Analisis individual")

            selected = st.selectbox(
                "Selecciona un ticker",
                results["Ticker"].tolist()
            )

            chart_data = prices[selected].dropna()

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=chart_data.index,
                    y=chart_data.values,
                    mode="lines",
                    name="Precio de cierre"
                )
            )

            # Ventana analizada
            recent = chart_data.iloc[-window:]

            fig.add_trace(
                go.Scatter(
                    x=recent.index,
                    y=recent.values,
                    mode="lines",
                    name="Ventana analizada",
                    line=dict(width=3)
                )
            )

            fig.update_layout(
                title=f"{selected} | Precio de cierre ajustado",
                template="plotly_dark",
                height=450,
                xaxis_title="Fecha",
                yaxis_title="Precio",
                hovermode="x unified"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Indicadores individuales
            selected_data = results[
                results["Ticker"] == selected
            ].iloc[0]

            a, b, c, d = st.columns(4)

            a.metric(
                "Clasificacion",
                selected_data["Estado"]
            )

            b.metric(
                "Planitud",
                f'{selected_data["Planitud (%)"]:.1f}%'
            )

            c.metric(
                "Rango",
                f'{selected_data["Rango (%)"]:.2f}%'
            )

            d.metric(
                "Frecuencia plana",
                f'{selected_data["Frecuencia plana (%)"]:.1f}%'
            )

            # ==============================================
            # TODOS LOS RESULTADOS
            # ==============================================

            st.markdown("---")

            with st.expander("Consultar todos los activos"):

                st.dataframe(
                    results.round(4),
                    use_container_width=True,
                    hide_index=True
                )

            # ==============================================
            # EXPORTACION
            # ==============================================

            csv = results.to_csv(
                index=False
            ).encode("utf-8-sig")

            st.download_button(
                "DESCARGAR RESULTADOS CSV",
                data=csv,
                file_name="nopal_quant_flat_detector.csv",
                mime="text/csv",
                use_container_width=True
            )

            # ==============================================
            # ERRORES
            # ==============================================

            if errors:

                with st.expander(
                    f"Tickers sin descarga ({len(errors)})"
                ):

                    st.write(errors)

            st.success("Analisis finalizado correctamente.")

st.markdown("---")

st.caption(
    "NOPAL QUANT | Quantitative Decision Tools | "
    "oportunities always"
)


st.markdown("[App Bitcoin](https://app-bitcoin-zdpaws8phg4pmnvyfatacf.streamlit.app/)")
st.markdown("[Análisis financiero](https://retoactinver-7ugnxpfgupkdufnskngbvg.streamlit.app/)")
st.markdown("[Quantum analysis](https://appquantum-zbioqwq62gsyfz36cqjeoj.streamlit.app/)")
st.markdown("[Reforcement Learning](https://b8rvvwhhdmfegkkcpwreoc.streamlit.app/)")
st.markdown("[Simult. Simulación Monte Carlo](https://simulmc-kq7fbvqbafqnateomyp8qp.streamlit.app/)")
st.markdown("[Simulación Monte Carlo](https://dr42zwffvmeo7pls3snkuv.streamlit.app/)")
st.markdown("[VaR-Drawdown](https://appvar-kj9zh5egahy4lfhwrkf732.streamlit.app/)")
