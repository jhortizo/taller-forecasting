"""Funciones de forecasting con pandas, statsmodels y scikit-learn.

Todos los modelos se usan igual:

    modelo = sarimax("ventas", order=(1, 1, 1))      # se configura
    pronostico = modelo(historia, h, futuro)          # se entrena y pronostica

- historia: DataFrame ordenado en el tiempo, con la columna objetivo y las variables externas.
- h: número de pasos a pronosticar (horizonte).
- futuro: DataFrame con las variables externas de los próximos h pasos (None si no hay).
- pronostico: DataFrame de h filas con `pred` y, si el modelo los da, `lower` y `upper`.

Por eso cualquier modelo sirve en `backtest` y en `plot_fan`.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


def mae(y, p) -> float:
    """Error absoluto medio: en promedio, por cuánto me equivoco (en unidades de y)."""
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    """Raíz del error cuadrático medio: como el MAE, pero castiga más los errores grandes."""
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# ---------------------------------------------------------------------------
# Modelos de referencia
# ---------------------------------------------------------------------------


def naive(target: str):
    """Repite el último valor observado: y(t+k) = y(t).

    Args:
        target: columna a pronosticar.
    """

    def fit_forecast(hist, h, future=None):
        return pd.DataFrame({"pred": np.repeat(float(hist[target].iloc[-1]), h)})

    return fit_forecast


def seasonal_naive(target: str, m: int):
    """Repite el último ciclo: y(t+k) = y(t+k-m).

    Args:
        target: columna a pronosticar.
        m: largo del ciclo en pasos (7 para datos diarios con ciclo semanal,
            24 para horarios con ciclo diario, 52 para semanales con ciclo anual).
    """

    def fit_forecast(hist, h, future=None):
        last = hist[target].iloc[-m:].to_numpy(dtype=float)
        return pd.DataFrame({"pred": np.resize(last, h)})

    return fit_forecast


# ---------------------------------------------------------------------------
# Modelos estadísticos (statsmodels)
# ---------------------------------------------------------------------------


def ets(target: str, trend: str | None = "add", seasonal: str | None = None, m: int | None = None,
        level: float = 0.9, window: int | None = None):
    """Suavizamiento exponencial (ETS / Holt-Winters), con intervalos.

    Args:
        target: columna a pronosticar.
        trend: "add" para tendencia (amortiguada) o None sin tendencia.
        seasonal: "add" para estacionalidad o None sin estacionalidad.
            Con trend=None y seasonal=None es suavizamiento exponencial simple.
        m: largo del ciclo estacional (obligatorio si seasonal no es None).
        level: nivel del intervalo (0.9 = 90 %).
        window: si se da, entrena solo con las últimas `window` filas.
    """
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    def fit_forecast(hist, h, future=None):
        y = hist[target].astype(float)
        if window:
            y = y.iloc[-window:]
        y = y.reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = ETSModel(y, error="add", trend=trend, seasonal=seasonal, seasonal_periods=m,
                           damped_trend=trend is not None).fit(disp=False)
        fc = res.get_prediction(start=len(y), end=len(y) + h - 1).summary_frame(alpha=1 - level)
        return pd.DataFrame({"pred": fc["mean"].to_numpy(),
                             "lower": fc["pi_lower"].to_numpy(), "upper": fc["pi_upper"].to_numpy()})

    return fit_forecast


def sarimax(target: str, order=(1, 0, 0), seasonal_order=(0, 0, 0, 0), exog: list[str] | None = None,
            trend: str | None = None, level: float = 0.9, window: int | None = None):
    """ARIMA, SARIMA o SARIMAX, con intervalos.

    Args:
        target: columna a pronosticar.
        order: (p, d, q). p = rezagos propios (AR), d = veces que se diferencia (I),
            q = errores pasados (MA).
        seasonal_order: (P, D, Q, m). Lo mismo, pero en los rezagos m, 2m, ...
            (0, 0, 0, 0) = sin estacionalidad.
        exog: columnas de variables externas. Sus valores para los h pasos deben
            venir en `futuro`.
        trend: "c" para agregar constante, "t" tendencia lineal, None nada.
        level: nivel del intervalo (0.9 = 90 %).
        window: si se da, entrena solo con las últimas `window` filas (más rápido
            con series largas).
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    def fit_forecast(hist, h, future=None):
        hist = hist.iloc[-window:] if window else hist
        y = hist[target].astype(float).reset_index(drop=True)
        X = hist[exog].astype(float).reset_index(drop=True) if exog else None
        Xf = future[exog].astype(float).reset_index(drop=True).iloc[:h] if exog else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = SARIMAX(y, exog=X, order=order, seasonal_order=seasonal_order, trend=trend).fit(disp=False)
        fc = res.get_forecast(h, exog=Xf)
        ci = fc.conf_int(alpha=1 - level)
        return pd.DataFrame({"pred": fc.predicted_mean.to_numpy(),
                             "lower": ci.iloc[:, 0].to_numpy(), "upper": ci.iloc[:, 1].to_numpy()})

    return fit_forecast


# ---------------------------------------------------------------------------
# Machine learning con rezagos (scikit-learn)
# ---------------------------------------------------------------------------


def lag_table(y: pd.Series, lags: list[int], extra: pd.DataFrame | None = None) -> pd.DataFrame:
    """Convierte una serie en tabla: una columna `lag_k` = y(t-k) por cada k en `lags`.

    Args:
        y: la serie.
        lags: rezagos a incluir, por ejemplo [1, 2, 7].
        extra: columnas adicionales para pegar a la tabla (mismo índice que y).
    """
    X = pd.DataFrame({f"lag_{k}": y.shift(k) for k in lags}, index=y.index)
    if extra is not None:
        X = pd.concat([X, extra], axis=1)
    return X


def ml_recursive(model, target: str, lags: list[int], exog: list[str] | None = None, diff: bool = False):
    """Usa cualquier regresor de scikit-learn como modelo de forecasting recursivo.

    Entrena el modelo para predecir el siguiente paso a partir de los rezagos y de
    `exog`. Para varios pasos, cada predicción se usa como rezago de la siguiente.

    Args:
        model: regresor de scikit-learn sin entrenar, por ejemplo Ridge() o
            HistGradientBoostingRegressor().
        target: columna a pronosticar.
        lags: rezagos de target que usa el modelo, por ejemplo [1, 2, 7].
        exog: columnas externas (calendario, clima). Sus valores para los h pasos
            deben venir en `futuro`.
        diff: si es True, el modelo aprende el cambio y(t) - y(t-1) en vez del valor.
            Útil con árboles cuando la serie tiene tendencia, porque un árbol no
            predice valores por fuera de los que vio al entrenar.
    """
    exog = exog or []

    def fit_forecast(hist, h, future=None):
        y = hist[target].astype(float).reset_index(drop=True)
        z = y.diff() if diff else y
        extra = hist[exog].reset_index(drop=True) if exog else None
        X = lag_table(z, lags, extra)
        ok = X.notna().all(axis=1) & z.notna()
        fitted = clone(model).fit(X[ok], z[ok])

        zs, ys, preds = list(z), list(y), []
        for k in range(h):
            row = {f"lag_{j}": zs[-j] for j in lags}
            for c in exog:
                row[c] = future[c].iloc[k]
            step = float(fitted.predict(pd.DataFrame([row])[X.columns])[0])
            zs.append(step)
            ys.append(ys[-1] + step if diff else step)
            preds.append(ys[-1])
        return pd.DataFrame({"pred": preds})

    return fit_forecast


# ---------------------------------------------------------------------------
# Evaluación
# ---------------------------------------------------------------------------


def backtest(models: dict, df: pd.DataFrame, target: str, h: int, n_origins: int = 5,
             step: int | None = None) -> pd.DataFrame:
    """Evalúa modelos como si se hubieran usado en el pasado (ventana creciente).

    Para cada origen: entrena con todo lo anterior, pronostica h pasos y compara
    con lo que pasó.

    Args:
        models: {nombre: modelo}, modelos creados con las funciones de este módulo.
        df: datos completos, ordenados en el tiempo.
        target: columna a pronosticar.
        h: pasos a pronosticar en cada origen.
        n_origins: cuántos orígenes (más orígenes = evaluación más confiable).
        step: filas entre un origen y el siguiente (por defecto h). Los orígenes
            son los últimos posibles, contando hacia atrás desde el final.

    Returns:
        Una fila por (modelo, origen, paso) con `real`, `pred` y `error` = real - pred.
    """
    step = step or h
    origins = sorted(len(df) - h - i * step for i in range(n_origins))
    rows = []
    for o in origins:
        hist, fut = df.iloc[:o], df.iloc[o:o + h]
        for name, f in models.items():
            p = f(hist, h, fut)
            rows.append(pd.DataFrame({
                "modelo": name, "origen": o, "paso": np.arange(1, h + 1),
                "real": fut[target].to_numpy(dtype=float), "pred": p["pred"].to_numpy(),
            }))
    out = pd.concat(rows, ignore_index=True)
    out["error"] = out["real"] - out["pred"]
    return out


def scores(bt: pd.DataFrame, baseline: str | None = None) -> pd.DataFrame:
    """MAE y RMSE por modelo, ordenados de mejor a peor.

    Args:
        bt: resultado de `backtest`.
        baseline: nombre del modelo de referencia. Si se da, agrega `MAE_rel` =
            MAE del modelo / MAE de la referencia (menor que 1 = le gana).
    """
    s = pd.DataFrame({
        "MAE": bt.groupby("modelo").apply(lambda g: mae(g.real, g.pred)),
        "RMSE": bt.groupby("modelo").apply(lambda g: rmse(g.real, g.pred)),
    })
    if baseline:
        s["MAE_rel"] = s["MAE"] / s.loc[baseline, "MAE"]
    return s.sort_values("MAE").round(2)


def error_by_step(bt: pd.DataFrame) -> pd.DataFrame:
    """MAE por paso del horizonte (filas) y modelo (columnas)."""
    return bt.assign(abs_err=bt.error.abs()).pivot_table(index="paso", columns="modelo", values="abs_err")


def empirical_intervals(bt: pd.DataFrame, model: str, level: float = 0.9) -> pd.DataFrame:
    """Intervalos a partir de los errores del backtest, paso por paso.

    Sirve para modelos que no traen intervalos propios, como los de ML.

    Args:
        bt: resultado de `backtest` (conviene que tenga 20 orígenes o más).
        model: nombre del modelo en `bt`.
        level: nivel del intervalo (0.9 = 90 %).

    Returns:
        Por paso, `lo` y `hi`: cuantiles del error que se suman a la predicción.
    """
    e = bt[bt.modelo == model].groupby("paso")["error"]
    a = (1 - level) / 2
    return pd.DataFrame({"lo": e.quantile(a), "hi": e.quantile(1 - a)}).reset_index()


def add_intervals(forecast: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    """Agrega `lower` y `upper` a un pronóstico usando `empirical_intervals`."""
    f = forecast.copy()
    f["lower"] = f["pred"].to_numpy() + intervals["lo"].to_numpy()[: len(f)]
    f["upper"] = f["pred"].to_numpy() + intervals["hi"].to_numpy()[: len(f)]
    return f


# ---------------------------------------------------------------------------
# Gráficas (plotly)
# ---------------------------------------------------------------------------

AZUL, NARANJA, NAVY, GRIS = "#0E65F0", "#E69138", "#060C1C", "#9AA3B5"
PALETA = [AZUL, NARANJA, "#1E9E6A", "#8E44AD", "#C0392B", "#16A085"]


def plotly_style():
    """Activa la plantilla de colores del taller para todas las gráficas de plotly."""
    import plotly.graph_objects as go
    import plotly.io as pio

    pio.templates["taller"] = go.layout.Template(layout=dict(
        font=dict(family="Archivo, Arial", size=14, color="#21242B"),
        colorway=PALETA, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(showgrid=False, linecolor="#D9D9D9"), yaxis=dict(gridcolor="#EFEFEF"),
        title=dict(font=dict(size=20, color=AZUL)), legend=dict(orientation="h", y=1.1),
        margin=dict(l=40, r=20, t=80, b=40), height=420,
    ))
    pio.templates.default = "plotly_white+taller"


def plot_fan(hist: pd.DataFrame, x: str, target: str, forecasts: dict, real: pd.DataFrame | None = None,
             last: int = 120, title: str = ""):
    """Grafica la historia y uno o varios pronósticos con su intervalo.

    Args:
        hist: datos de entrenamiento.
        x: columna de fechas.
        target: columna pronosticada.
        forecasts: {nombre: pronóstico}. Si un pronóstico no trae la columna x,
            se usan las fechas de `real`.
        real: valores reales del periodo pronosticado, para comparar.
        last: cuántas filas finales de la historia mostrar.
        title: título de la gráfica.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    hh = hist.tail(last)
    fig.add_scatter(x=hh[x], y=hh[target], name="historia", line=dict(color=NAVY, width=1.5))
    if real is not None:
        fig.add_scatter(x=real[x], y=real[target], name="real", line=dict(color=GRIS, width=2, dash="dot"))
    for i, (name, fc) in enumerate(forecasts.items()):
        c = PALETA[i % len(PALETA)]
        xs = list(fc[x]) if x in fc else list(real[x])[: len(fc)]
        if "lower" in fc:
            fig.add_scatter(x=xs + xs[::-1], y=list(fc["upper"]) + list(fc["lower"])[::-1],
                            fill="toself", fillcolor=c, opacity=0.18, line=dict(width=0),
                            name=f"{name} 90 %", hoverinfo="skip")
        fig.add_scatter(x=xs, y=fc["pred"], name=name, line=dict(color=c, width=2.5))
    fig.update_layout(title=title)
    return fig
