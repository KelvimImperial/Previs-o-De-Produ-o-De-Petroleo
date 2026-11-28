import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings('ignore')

TARGET = 'BORE_OIL_VOL'
SEED = 42

# Configuração da página
st.set_page_config(
    page_title=" Sistema de previsão de produção de petróleo",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main > div { padding-top: 2rem; }
    .stMetric {
        background-color: #f0f2f6;
        border: 1px solid #e1e5ea;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Modelo
# ----------------------------------------------------------------------
class OilProductionForecaster:
    def __init__(self):
        self.model = None
        self.feature_scalers = {}
        self.training_history = None
        self.forecast_mode = "univariate"  # ou "multivariate"
        self.split_idx = None   # nº de sequências de treino
        self.fit_rows = None    # nº de linhas usadas para ajustar os escaladores

    def prepare_data(self, df, target_col, feature_cols, lookback_days,
                     forecast_mode="univariate", train_ratio=0.8):
        """Cria as sequências para o LSTM.

        - O alvo (produção) é normalizado POR JANELA: cada janela é dividida pela sua própria média
          e o modelo prevê a razão entre o próximo valor e essa média. Assim o modelo não depende do
          nível absoluto da produção, que desce ao longo da vida do poço (o teste fica fora da gama do treino).
        - As restantes variáveis usam MinMax ajustado APENAS com as linhas de treino (sem fuga de dados).
        - A coluna alvo fica sempre na posição 0.
        Devolve X, y (razões) e refs (médias das janelas, para voltar a bbl/dia).
        """
        self.forecast_mode = forecast_mode
        self.feature_scalers = {}

        n_seq = len(df) - lookback_days
        self.split_idx = int(n_seq * train_ratio)
        self.fit_rows = lookback_days + self.split_idx

        target = df[target_col].values.astype(float)
        others = []
        if forecast_mode != "univariate":
            for col in feature_cols:
                if col != target_col:
                    sc = MinMaxScaler()
                    sc.fit(df[[col]].iloc[:self.fit_rows])
                    self.feature_scalers[col] = sc
                    others.append(sc.transform(df[[col]]))
        others = np.concatenate(others, axis=1) if others else None

        X, y, refs = [], [], []
        for i in range(lookback_days, len(target)):
            win = target[i - lookback_days:i]
            ref = max(win.mean(), 1e-6)
            x = (win / ref).reshape(-1, 1)
            if others is not None:
                x = np.concatenate([x, others[i - lookback_days:i]], axis=1)
            X.append(x)
            y.append(target[i] / ref)
            refs.append(ref)
        return np.array(X, dtype='float32'), np.array(y, dtype='float32'), np.array(refs)

    def build_last_window(self, df, target_col, feature_cols, lookback_days):
        """Últimos `lookback_days` dias de `df` (inclui o dia mais recente): (alvo bruto, outras variáveis escaladas)."""
        target = df[target_col].values.astype(float)[-lookback_days:]
        others = None
        if self.forecast_mode != "univariate":
            parts = [self.feature_scalers[c].transform(df[[c]]) for c in feature_cols if c != target_col]
            if parts:
                others = np.concatenate(parts, axis=1)[-lookback_days:]
        return target, others

    def build_model(self, input_shape, lstm_units=50, learning_rate=0.001):
        layers = [
            Input(shape=input_shape),
            LSTM(lstm_units, return_sequences=True),
            Dropout(0.2),
            LSTM(max(lstm_units // 2, 4), return_sequences=False),
            Dropout(0.2),
            Dense(25, activation='relu'),
        ]
        if self.forecast_mode != "univariate":
            layers.append(Dropout(0.1))
        layers.append(Dense(1))

        model = Sequential(layers)
        model.compile(optimizer=Adam(learning_rate=learning_rate), loss='mse', metrics=['mae'])
        return model

    def train_model(self, X_train, y_train, epochs=50, batch_size=32, validation_split=0.2,
                    lstm_units=50, learning_rate=0.001):
        tf.keras.utils.set_random_seed(SEED)  # resultados reproduzíveis
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.build_model(input_shape, lstm_units, learning_rate)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5),
        ]
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            shuffle=False,
            verbose=0,
            callbacks=callbacks
        )
        self.training_history = history
        return history

    def predict(self, X, refs):
        """Previsão de 1 dia à frente, em bbl/dia."""
        ratios = self.model.predict(X, verbose=0).flatten()
        return ratios * np.asarray(refs)

    def _step(self, x):
        return float(self.model(np.asarray(x, dtype='float32')[None, ...], training=False).numpy()[0, 0])

    def forecast_future(self, last_window, days_ahead, feature_cols=None, df=None):
        """Previsão recursiva de vários dias. `last_window` vem de build_last_window."""
        target_hist, others = last_window
        target_hist = np.asarray(target_hist, dtype=float).copy()
        others = None if others is None else np.asarray(others, dtype=float).copy()
        forecast = []

        trends, recent, rng = {}, None, np.random.default_rng(SEED)
        if others is not None:
            recent = df[feature_cols].tail(60).ffill()
            for col in feature_cols[1:]:
                values = recent[col].dropna().values
                trends[col] = np.polyfit(np.arange(len(values)), values, 1)[0] if len(values) > 10 else 0

        for day in range(days_ahead):
            ref = max(target_hist.mean(), 1e-6)
            x = (target_hist / ref).reshape(-1, 1)
            if others is not None:
                x = np.concatenate([x, others], axis=1)
            value = max(0.0, self._step(x) * ref)
            forecast.append(value)
            target_hist = np.append(target_hist[1:], value)

            if others is not None:
                nxt = []
                for col in feature_cols[1:]:
                    projected = recent[col].iloc[-1] + trends[col] * day * (0.95 ** day)
                    projected += rng.normal(0, recent[col].std() * 0.02)
                    norm = self.feature_scalers[col].transform(pd.DataFrame({col: [projected]}))[0, 0]
                    nxt.append(np.clip(norm, 0, 1))
                others = np.vstack([others[1:], np.array(nxt)[None, :]])
        return np.array(forecast)


# ----------------------------------------------------------------------
# Métricas e avaliação
# ----------------------------------------------------------------------
def calculate_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    mask = np.isfinite(actual) & np.isfinite(predicted)
    a, p = actual[mask], predicted[mask]
    if len(a) == 0:
        return {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MAPE': np.nan,
                'R2': np.nan, 'MASE': np.nan, 'Data_Points': 0}

    mse = mean_squared_error(a, p)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(a, p)

    nz = a != 0
    if np.sum(nz) > 0:
        mape = np.mean(np.abs((a[nz] - p[nz]) / a[nz])) * 100
    else:
        mape = np.mean(np.abs(a - p) / (np.abs(a) + np.abs(p) + 1e-8)) * 100

    ss_res = np.sum((a - p) ** 2)
    ss_tot = np.sum((a - np.mean(a)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

    if len(a) > 1:
        naive_err = np.mean(np.abs(np.diff(a)))
        mase = mae / naive_err if naive_err != 0 else np.nan
    else:
        mase = np.nan

    return {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape,
            'R2': r2, 'MASE': mase, 'Data_Points': len(a)}


def avaliar_modelo(m, naive, test_mean, mode, zero_mode, n_zeros_test):
    """Avaliação coerente: compara com o nível do TESTE e com a previsão ingénua."""
    rel = m['RMSE'] / test_mean if test_mean > 0 else float('inf')
    if rel < 0.10:
        nivel = "Excelente"
    elif rel < 0.20:
        nivel = "Bom"
    elif rel < 0.30:
        nivel = "Razoável"
    else:
        nivel = "Fraco"

    supera = m['RMSE'] < naive['RMSE']
    r2 = m.get('R2', 0)
    if not supera and nivel in ("Excelente", "Bom"):
        nivel = "Razoável"
    if r2 < 0.5 and nivel == "Excelente":
        nivel = "Bom"  # RMSE baixo com R² baixo: pouca variação explicada, não merece "Excelente"
    recs = []
    if supera:
        recs.append("✅ O modelo supera a previsão ingénua (repetir o valor do dia anterior) nos dados de teste.")
        recs.append("🔄 Valide com dados reais e com outros horizontes antes de usar o resultado em decisões operacionais.")
    else:
        recs.append("⚠️ O modelo NÃO supera a previsão ingénua (repetir o valor do dia anterior): "
                    "neste conjunto de dados o LSTM não está a acrescentar valor.")

    if r2 < 0.5:
        recs.append("📈 R² baixo: tente aumentar a janela de histórico e/ou as épocas de treino.")
        if mode == "multivariate":
            recs.append("🔄 Compare com o modo univariado, que costuma ser mais estável.")
    if zero_mode == "keep" and n_zeros_test > 0:
        recs.append(f"🛑 O período de teste tem {n_zeros_test} dias de paragem (produção = 0), "
                    "que ninguém consegue prever e dominam o erro. Experimente 'Interpolar' nos dias de paragem.")
    if m.get('MAPE', 0) > 50:
        recs.append("📊 MAPE elevado: dê mais atenção ao RMSE e ao MAE.")
    if nivel == "Fraco":
        recs.append("🔧 Ajuste os hiperparâmetros (épocas, taxa de aprendizagem, unidades) e verifique a qualidade dos dados.")
    recs.append("💾 Guarde a configuração do modelo para comparar execuções futuras.")
    recs.append("📈 Acompanhe a precisão ao longo do tempo e volte a treinar quando chegarem dados novos.")
    return nivel, rel, supera, recs


def referencia_declinio(values, dias, janela=90):
    """Referência simples: declínio exponencial ajustado aos últimos `janela` dias."""
    v = np.asarray(values, dtype=float)[-janela:]
    pos = np.where(v > 0)[0]
    if len(pos) < 10:
        return None
    b, a = np.polyfit(pos, np.log(v[pos]), 1)
    t_future = np.arange(len(v), len(v) + dias)
    return np.exp(a + b * t_future)


# ----------------------------------------------------------------------
# Dados e pipeline
# ----------------------------------------------------------------------
def carregar_dados(uploaded_file):
    df = pd.read_csv(uploaded_file)
    faltam = [c for c in ('DATEPRD', TARGET) if c not in df.columns]
    if faltam:
        raise ValueError(f"O CSV não tem as colunas obrigatórias: {', '.join(faltam)}")
    try:
        df['DATEPRD'] = pd.to_datetime(df['DATEPRD'], format='%d-%b-%y')
    except (ValueError, TypeError):
        df['DATEPRD'] = pd.to_datetime(df['DATEPRD'], dayfirst=True)
    return df.sort_values('DATEPRD').reset_index(drop=True)


def preparar_serie(df, features, zero_mode):
    """Série diária contínua, com datas. Remove o período antes da 1.ª produção e trata as paragens."""
    s = df[['DATEPRD'] + features].copy().reset_index(drop=True)
    s[features] = s[features].astype(float)

    com_producao = s.index[s[TARGET] > 0]
    if len(com_producao) == 0:
        raise ValueError("Não existem dias com produção de petróleo (> 0) nos dados.")
    s = s.loc[com_producao[0]:].reset_index(drop=True)

    was_zero = (s[TARGET] == 0).values
    if zero_mode == "interpolate":
        s.loc[was_zero, TARGET] = np.nan
    s[features] = s[features].interpolate(method='linear', limit_direction='both')
    s['_was_zero'] = was_zero
    return s.dropna(subset=features).reset_index(drop=True)


def treinar_e_prever(df, features, lookback_days, forecast_days, epochs,
                     learning_rate, lstm_units, forecast_mode, zero_mode):
    series = preparar_serie(df, features, zero_mode)
    minimo = lookback_days + 100
    if len(series) < minimo:
        raise ValueError(f"Dados insuficientes: são necessários pelo menos {minimo} registos "
                         f"depois da limpeza, mas existem {len(series)}. "
                         "Reduza a janela de histórico ou verifique a qualidade dos dados.")

    fc = OilProductionForecaster()
    X, y, refs = fc.prepare_data(series, TARGET, features, lookback_days, forecast_mode)
    split = fc.split_idx
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    refs_train, refs_test = refs[:split], refs[split:]

    history = fc.train_model(X_train, y_train, epochs=epochs,
                             lstm_units=lstm_units, learning_rate=learning_rate)

    train_pred = fc.predict(X_train, refs_train)
    test_pred = fc.predict(X_test, refs_test)
    train_actual, test_actual = y_train * refs_train, y_test * refs_test
    naive_test = X_test[:, -1, 0] * refs_test  # "repetir o valor do dia anterior"

    dates = series['DATEPRD'].iloc[lookback_days:].reset_index(drop=True)
    train_dates = dates.iloc[:split].reset_index(drop=True)
    test_dates = dates.iloc[split:].reset_index(drop=True)
    zero_test = series['_was_zero'].values[lookback_days:][split:]

    metrics = calculate_metrics(test_actual, test_pred)
    naive_metrics = calculate_metrics(test_actual, naive_test)
    prod = ~zero_test
    if prod.sum() > 1:
        metrics_prod = calculate_metrics(test_actual[prod], test_pred[prod])
        naive_prod = calculate_metrics(test_actual[prod], naive_test[prod])
    else:
        metrics_prod = naive_prod = None

    # Backtest honesto: previsão recursiva de vários dias vs. o que aconteceu no teste
    backtest = None
    h = min(forecast_days, len(test_actual))
    if h >= 5:
        treino_df = series.iloc[:fc.fit_rows]
        window = fc.build_last_window(treino_df, TARGET, features, lookback_days)
        bt_fc = fc.forecast_future(window, h, features, treino_df)
        bt_actual = test_actual[:h]
        flat = np.full(h, naive_test[0])
        backtest = {'dias': h, 'modelo': calculate_metrics(bt_actual, bt_fc),
                    'ingenuo': calculate_metrics(bt_actual, flat)}

    # Previsão futura (a partir do dia mais recente)
    window = fc.build_last_window(series, TARGET, features, lookback_days)
    future = fc.forecast_future(window, forecast_days, features, series)
    referencia = referencia_declinio(series[TARGET].values, forecast_days)

    # Coerência da tendência: previsão a subir num histórico em declínio?
    recente = series[TARGET].values[-60:]
    pos = np.where(recente > 0)[0]
    hist_slope = np.polyfit(pos, recente[pos], 1)[0] if len(pos) > 10 else 0
    trend_conflict = bool(hist_slope < 0 and future[-1] - future[0] > 0.02 * max(future[0], 1e-6))

    last_date = series['DATEPRD'].iloc[-1]
    forecast_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=forecast_days, freq='D')

    nivel, rel, supera, recs = avaliar_modelo(
        metrics, naive_metrics, float(np.mean(test_actual)), forecast_mode, zero_mode, int(zero_test.sum()))

    return {
        'forecaster': fc, 'series': series, 'history': history,
        'future': future, 'forecast_dates': forecast_dates, 'referencia': referencia,
        'trend_conflict': trend_conflict,
        'train_actual': train_actual, 'train_pred': train_pred, 'train_dates': train_dates,
        'test_actual': test_actual, 'test_pred': test_pred, 'test_dates': test_dates,
        'naive_test': naive_test,
        'metrics': metrics, 'naive_metrics': naive_metrics,
        'metrics_prod': metrics_prod, 'naive_prod': naive_prod, 'backtest': backtest,
        'nivel': nivel, 'rel': rel, 'supera': supera, 'recs': recs,
        'n_zeros_test': int(zero_test.sum()), 'epochs_run': len(history.history['loss']),
        'config': {
            'timestamp': datetime.now().isoformat(),
            'forecast_mode': forecast_mode, 'zero_mode': zero_mode,
            'lookback_days': lookback_days, 'forecast_days': forecast_days,
            'lstm_units': lstm_units, 'learning_rate': learning_rate,
            'epochs_max': epochs, 'epochs_run': len(history.history['loss']),
            'features': features,
        },
    }


# ----------------------------------------------------------------------
# Resultados
# ----------------------------------------------------------------------
def _linha_vertical(fig, x, texto):
    fig.add_shape(type="line", x0=x, x1=x, y0=0, y1=1, yref="paper",
                  line=dict(color="gray", width=1.5, dash="dash"))
    fig.add_annotation(x=x, y=1, yref="paper", text=texto, showarrow=False, yshift=10)


def mostrar_resultados(res):
    m, nm = res['metrics'], res['naive_metrics']
    series = res['series']
    future = res['future']
    nivel_icon = {"Excelente": "🟢", "Bom": "🟡", "Razoável": "🟠", "Fraco": "🔴"}[res['nivel']]

    st.header("📈 Resultados e Análise")
    st.caption("As métricas abaixo avaliam a previsão de **1 dia à frente** no período de teste (últimos 20% dos dados). "
               "A previsão de vários dias é recursiva e tem erro maior: veja o backtest mais abaixo.")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("RMSE (bbl/dia)", f"{m['RMSE']:.1f}")
    c2.metric("MAE (bbl/dia)", f"{m['MAE']:.1f}")
    c3.metric("R²", f"{m['R2']:.3f}")
    c4.metric("MASE", "N/D" if np.isnan(m['MASE']) else f"{m['MASE']:.2f}",
              help="MASE < 1: melhor que repetir o valor do dia anterior.")
    c5.metric("Previsão média (bbl/dia)", f"{np.mean(future):.0f}")

    if res['trend_conflict']:
        st.warning("⚠️ A previsão sobe, mas o histórico recente do poço está em declínio. Num poço em depleção "
                   "isto é pouco plausível: trate a tendência desta previsão com cautela e compare com a linha de "
                   "referência de declínio exponencial no gráfico.")
    if res['config']['zero_mode'] == "interpolate":
        st.caption("ℹ️ Os dias de paragem foram interpolados: a previsão representa o potencial de produção "
                   "**sem paragens**, não inclui paragens futuras.")

    # Gráficos: previsão e ajuste no teste
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        hist = series.tail(180)
        fig.add_trace(go.Scatter(x=hist['DATEPRD'], y=hist[TARGET], mode='lines', name='Produção histórica',
                                 line=dict(color='#2E86AB', width=2)))
        fig.add_trace(go.Scatter(x=res['forecast_dates'], y=future, mode='lines+markers', name='Previsão LSTM',
                                 line=dict(color='#A23B72', width=3, dash='dash'), marker=dict(size=5)))
        if res['referencia'] is not None:
            fig.add_trace(go.Scatter(x=res['forecast_dates'], y=res['referencia'], mode='lines',
                                     name='Referência: declínio exponencial',
                                     line=dict(color='#444', width=2, dash='dot')))
        fig.add_trace(go.Scatter(x=[hist['DATEPRD'].iloc[-1], res['forecast_dates'][0]],
                                 y=[hist[TARGET].iloc[-1], future[0]], mode='lines',
                                 line=dict(color='gray', width=1, dash='dot'),
                                 showlegend=False, hoverinfo='skip'))
        fig.update_layout(title="Previsão da Produção de Petróleo", xaxis_title="Data",
                          yaxis_title="Produção (bbl/dia)", height=420, hovermode='x unified',
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, width='stretch')

    with col2:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=res['test_dates'], y=res['test_actual'], mode='lines', name='Real',
                                 line=dict(color='#2E86AB', width=2)))
        fig.add_trace(go.Scatter(x=res['test_dates'], y=res['test_pred'], mode='lines', name='LSTM (1 dia à frente)',
                                 line=dict(color='#A23B72', width=2, dash='dash')))
        fig.add_trace(go.Scatter(x=res['test_dates'], y=res['naive_test'], mode='lines',
                                 name='Ingénua (dia anterior)', line=dict(color='#999', width=1.5, dash='dot')))
        fig.update_layout(title="Período de Teste: Real vs Previsto", xaxis_title="Data",
                          yaxis_title="Produção (bbl/dia)", height=420, hovermode='x unified',
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, width='stretch')

    # Dispersão
    lo = float(min(res['test_actual'].min(), res['test_pred'].min()))
    hi = float(max(res['test_actual'].max(), res['test_pred'].max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res['test_actual'], y=res['test_pred'], mode='markers', name='Previsões de teste',
                             marker=dict(color='#667eea', size=8, opacity=0.7)))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode='lines', name='Previsão perfeita',
                             line=dict(color='#f5576c', width=2, dash='dash'), hoverinfo='skip'))
    fig.update_layout(title="Validação do Modelo: Real vs Previsto", xaxis_title="Produção real (bbl/dia)",
                      yaxis_title="Produção prevista (bbl/dia)", height=400)
    st.plotly_chart(fig, width='stretch')

    # Ajuste histórico completo
    st.subheader("📈 Ajuste Histórico Completo")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=res['train_dates'], y=res['train_actual'], mode='lines', name='Treino - Real',
                             line=dict(color='#FFA500', width=2)))
    fig.add_trace(go.Scatter(x=res['train_dates'], y=res['train_pred'], mode='lines', name='Treino - Previsto',
                             line=dict(color='#2E86AB', width=3, dash='dot')))
    fig.add_trace(go.Scatter(x=res['test_dates'], y=res['test_actual'], mode='lines', name='Teste - Real',
                             line=dict(color='#FFA500', width=2)))
    fig.add_trace(go.Scatter(x=res['test_dates'], y=res['test_pred'], mode='lines', name='Teste - Previsto',
                             line=dict(color='#A23B72', width=3, dash='dot')))
    _linha_vertical(fig, res['test_dates'].iloc[0], "Divisão Treino/Teste")
    fig.update_layout(title="Ajuste Histórico Completo: Treino + Teste", xaxis_title="Data",
                      yaxis_title="Produção de petróleo (bbl/dia)", height=480, hovermode='x unified',
                      legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1))
    st.plotly_chart(fig, width='stretch')

    # Avaliação
    st.header("📊 Avaliação do Desempenho do Modelo")
    col1, col2 = st.columns([2, 1])
    with col1:
        r2_txt = 'Bom ajuste' if m['R2'] > 0.7 else 'Ajuste moderado' if m['R2'] > 0.5 else 'Ajuste fraco'
        veredicto = "supera" if res['supera'] else "NÃO supera"
        st.markdown(f"""
        <div style="padding: 1rem; background: rgba(46, 134, 171, 0.1); border-radius: 0.5rem; border-left: 4px solid #2E86AB;">
            <h4>📊 Resumo do Desempenho</h4>
            <p><strong>Nível:</strong> {nivel_icon} {res['nivel']}</p>
            <p><strong>RMSE:</strong> {m['RMSE']:.1f} bbl/dia ({res['rel']*100:.1f}% da produção média do período de teste)</p>
            <p><strong>MAE:</strong> {m['MAE']:.1f} bbl/dia</p>
            <p><strong>R²:</strong> {m['R2']:.3f} ({r2_txt})</p>
            <p><strong>MAPE:</strong> {m['MAPE']:.1f}%</p>
            <p><strong>Previsão ingénua:</strong> RMSE {nm['RMSE']:.1f} bbl/dia. O modelo <strong>{veredicto}</strong> a previsão ingénua.</p>
            <p><strong>Amostras de teste:</strong> {m['Data_Points']} (dias de paragem no teste: {res['n_zeros_test']})</p>
            <p><strong>Treino:</strong> parou na época {res['epochs_run']} de {res['config']['epochs_max']}</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        h = res['history'].history
        fig = go.Figure()
        xs = list(range(1, len(h['loss']) + 1))
        fig.add_trace(go.Scatter(x=xs, y=h['loss'], mode='lines', name='Perda de treino',
                                 line=dict(color='#2E86AB', width=2)))
        if 'val_loss' in h:
            fig.add_trace(go.Scatter(x=xs, y=h['val_loss'], mode='lines', name='Perda de validação',
                                     line=dict(color='#A23B72', width=2)))
        fig.update_layout(title="Progresso do Treino", xaxis_title="Época", yaxis_title="Perda", height=300)
        st.plotly_chart(fig, width='stretch')

    # Comparação com a previsão ingénua
    st.subheader("⚖️ Modelo vs. Previsão Ingénua")
    linhas = [{'Avaliação': 'Teste, 1 dia à frente (todos os dias)',
               'RMSE LSTM': m['RMSE'], 'RMSE ingénua': nm['RMSE'], 'MAE LSTM': m['MAE'], 'MAE ingénua': nm['MAE']}]
    if res['metrics_prod'] is not None:
        linhas.append({'Avaliação': 'Teste, 1 dia à frente (só dias com produção real)',
                       'RMSE LSTM': res['metrics_prod']['RMSE'], 'RMSE ingénua': res['naive_prod']['RMSE'],
                       'MAE LSTM': res['metrics_prod']['MAE'], 'MAE ingénua': res['naive_prod']['MAE']})
    if res['backtest'] is not None:
        bt = res['backtest']
        linhas.append({'Avaliação': f"Backtest recursivo de {bt['dias']} dias",
                       'RMSE LSTM': bt['modelo']['RMSE'], 'RMSE ingénua': bt['ingenuo']['RMSE'],
                       'MAE LSTM': bt['modelo']['MAE'], 'MAE ingénua': bt['ingenuo']['MAE']})
    tabela = pd.DataFrame(linhas).set_index('Avaliação').round(1)
    st.table(tabela)
    st.caption("Ingénua = repetir o último valor conhecido. Valores mais baixos são melhores. "
               "O backtest simula uma previsão real: parte do fim do treino e prevê os dias seguintes sem ver o teste.")

    # Recomendações
    st.markdown("#### 💡 Recomendações")
    for rec in res['recs']:
        st.markdown(f"- {rec}")

    # Análise das variáveis
    feats = res['config']['features']
    if len(feats) > 1:
        st.subheader("🔍 Análise das Variáveis")
        corr = series[feats].corr()[TARGET].drop(TARGET)
        fig = go.Figure(data=go.Bar(x=corr.index, y=corr.values,
                                    marker_color=['#2E86AB' if v >= 0 else '#A23B72' for v in corr.values]))
        fig.update_layout(title="Correlação das Variáveis com a Produção de Petróleo",
                          xaxis_title="Variáveis", yaxis_title="Coeficiente de correlação", height=400)
        st.plotly_chart(fig, width='stretch')
        st.caption("Correlação não implica causalidade: variáveis com tendência ao longo do tempo "
                   "(como pressão ou injeção) podem parecer correlacionadas só por evoluírem em paralelo.")

    # Exportação
    st.header("💾 Exportar Resultados")
    forecast_df = pd.DataFrame({
        'Data': res['forecast_dates'],
        'Producao_Prevista_bbl_dia': future,
        'Referencia_Declinio_Exponencial_bbl_dia': res['referencia'] if res['referencia'] is not None else np.nan,
        'Modelo_RMSE': m['RMSE'], 'Modelo_MAE': m['MAE'], 'Modelo_R2': m['R2'], 'Modelo_MAPE': m['MAPE'],
    })
    resumo = [('RMSE', m['RMSE'], 'bbl/dia'), ('MAE', m['MAE'], 'bbl/dia'), ('R²', m['R2'], '-'),
              ('MAPE', m['MAPE'], '%'), ('MASE', m['MASE'], '-'),
              ('RMSE_ingenua', nm['RMSE'], 'bbl/dia'), ('MAE_ingenua', nm['MAE'], 'bbl/dia')]
    if res['backtest'] is not None:
        d = res['backtest']['dias']
        resumo += [(f'RMSE_backtest_{d}d', res['backtest']['modelo']['RMSE'], 'bbl/dia'),
                   (f'RMSE_backtest_{d}d_ingenua', res['backtest']['ingenuo']['RMSE'], 'bbl/dia')]
    resumo += [('Previsao_Media', float(np.mean(future)), 'bbl/dia'),
               ('Previsao_Minima', float(np.min(future)), 'bbl/dia'),
               ('Previsao_Maxima', float(np.max(future)), 'bbl/dia')]
    summary_df = pd.DataFrame(resumo, columns=['Metrica', 'Valor', 'Unidade'])

    config = dict(res['config'])
    config['performance'] = {'rmse': m['RMSE'], 'mae': m['MAE'], 'r2': m['R2'], 'mape': m['MAPE'],
                             'rmse_ingenua': nm['RMSE'], 'nivel': res['nivel']}
    hoje = datetime.now().strftime('%Y%m%d')

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("📥 Descarregar CSV da Previsão", forecast_df.to_csv(index=False),
                           file_name=f"previsao_producao_petroleo_{hoje}.csv", mime="text/csv")
    with c2:
        st.download_button("📊 Descarregar CSV do Resumo", summary_df.to_csv(index=False),
                           file_name=f"resumo_desempenho_modelo_{hoje}.csv", mime="text/csv")
    with c3:
        st.download_button("⚙️ Descarregar JSON da Configuração", json.dumps(config, indent=2),
                           file_name=f"configuracao_modelo_{hoje}.json", mime="application/json")


# ----------------------------------------------------------------------
# Aplicação
# ----------------------------------------------------------------------
def main():
    st.title("🛢️ Sistema de previsão de produção de petróleo")
    st.markdown("### Painel de Previsão da Produção de Petróleo com LSTM")
    st.caption("Projeto educacional: valide sempre os resultados com especialistas antes de os usar em decisões operacionais.")

    st.sidebar.header("🔧 Configuração do Modelo")
    forecast_mode = st.sidebar.selectbox(
        "Modo de Previsão", ["univariate", "multivariate"],
        format_func=lambda x: "Univariado" if x == "univariate" else "Multivariado",
        help="Univariado: usa apenas o histórico de produção (mais estável). "
             "Multivariado: usa também outras variáveis, projetadas por tendência (mais complexo).")
    lookback_days = st.sidebar.slider("Janela de Histórico (dias)", 7, 180, 60)
    forecast_days = st.sidebar.slider("Período de Previsão (dias)", 1, 180, 30)
    epochs = st.sidebar.slider("Épocas de Treino (máximo)", 10, 200, 50,
                               help="O treino pode parar antes, por paragem antecipada.")
    learning_rate = st.sidebar.selectbox("Taxa de Aprendizagem", [0.0001, 0.001, 0.01], index=1)
    lstm_units = st.sidebar.slider("Unidades LSTM", 10, 200, 50)
    zero_mode = st.sidebar.radio(
        "Dias de paragem (produção = 0)", ["interpolate", "keep"],
        format_func=lambda x: "Interpolar (recomendado)" if x == "interpolate" else "Manter zeros",
        help="Paragens operacionais não dependem do comportamento do reservatório e são imprevisíveis. "
             "Interpolar faz o modelo aprender a tendência de produção sem as paragens.")

    st.sidebar.header("📊 Seleção de Variáveis")

    uploaded_file = st.file_uploader("Carregar CSV com Dados de Produção", type=['csv'])

    if uploaded_file is None:
        st.info("👆 Carregue o ficheiro CSV com os dados de produção para começar.")
        st.markdown("""
        ### 📋 Formato de Dados Esperado

        O seu CSV deve conter colunas como:
        - **DATEPRD** (obrigatória): data de produção (formato DD-MMM-AA, por exemplo 01-Jan-18)
        - **BORE_OIL_VOL** (obrigatória): produção de petróleo (bbl/dia)
        - **AVG_DOWNHOLE_PRESSURE**: pressão no fundo do poço
        - **AVG_WHP_P**: pressão na cabeça do poço
        - **Total Water Injection**: volumes de injeção de água
        - **ON_STREAM_HRS**: horas de operação

        A ferramenta deteta e utiliza automaticamente as variáveis disponíveis.
        Os dados devem ser diários e ordenáveis por data.
        """)
        return

    # Novo ficheiro: limpar resultados antigos
    if st.session_state.get('nome_ficheiro') != uploaded_file.name:
        st.session_state['nome_ficheiro'] = uploaded_file.name
        st.session_state.pop('res', None)

    try:
        df = carregar_dados(uploaded_file)
    except Exception as e:
        st.error(f"❌ Erro ao carregar os dados: {e}")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📅 Total de Registos", len(df))
    c2.metric("🗓️ Intervalo de Datas", f"{(df['DATEPRD'].max() - df['DATEPRD'].min()).days} dias")
    dias_prod = int((df[TARGET] > 0).sum())
    c3.metric("⚡ Dias de Produção", f"{dias_prod} ({dias_prod / len(df) * 100:.1f}%)")
    c4.metric("📈 Produção Média", f"{df[TARGET].mean():.0f} bbl/dia")

    candidatas = [TARGET, 'ON_STREAM_HRS', 'AVG_DOWNHOLE_PRESSURE', 'AVG_DOWNHOLE_TEMPERATURE',
                  'AVG_WHP_P', 'AVG_CHOKE_SIZE_P', 'Total Water Injection']
    disponiveis = [f for f in candidatas if f in df.columns]
    padrao = [f for f in [TARGET, 'AVG_DOWNHOLE_PRESSURE', 'AVG_WHP_P', 'Total Water Injection'] if f in df.columns]
    selecionadas = st.sidebar.multiselect("Selecionar Variáveis", disponiveis, default=padrao)
    # A produção de petróleo fica sempre na primeira posição
    selected_features = [TARGET] + [f for f in selecionadas if f != TARGET]

    st.header("📊 Exploração dos Dados")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['DATEPRD'], y=df[TARGET], mode='lines', name='Produção de Petróleo',
                             line=dict(color='#667eea', width=2)))
    fig.update_layout(title="Produção Histórica de Petróleo", xaxis_title="Data",
                      yaxis_title="Produção (bbl/dia)", height=400)
    st.plotly_chart(fig, width='stretch')

    if len(selected_features) > 1:
        fig_corr = px.imshow(df[selected_features].corr(), title="Matriz de Correlação das Variáveis",
                             color_continuous_scale='RdBu_r', aspect='auto')
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, width='stretch')

    st.header("🤖 Treino do Modelo e Previsão")
    if st.button("🚀 Treinar Modelo LSTM e Gerar Previsão", type="primary"):
        with st.spinner("A treinar o modelo LSTM... Isto pode demorar alguns minutos."):
            try:
                st.session_state['res'] = treinar_e_prever(
                    df, selected_features, lookback_days, forecast_days, epochs,
                    learning_rate, lstm_units, forecast_mode, zero_mode)
            except ValueError as e:
                st.session_state.pop('res', None)
                st.error(f"❌ {e}")
            except Exception as e:
                st.session_state.pop('res', None)
                st.error(f"❌ Erro durante o treino: {e}")
                st.exception(e)

    res = st.session_state.get('res')
    if res is not None:
        texto = (f"Nível de desempenho: **{res['nivel']}** — RMSE = {res['metrics']['RMSE']:.1f} bbl/dia, "
                 f"R² = {res['metrics']['R2']:.3f}. "
                 f"{'O modelo supera' if res['supera'] else 'O modelo NÃO supera'} a previsão ingénua.")
        if res['nivel'] in ("Excelente", "Bom"):
            st.success("✅ Modelo treinado. " + texto)
        else:
            st.warning("⚠️ Modelo treinado, mas com limitações. " + texto)
        mostrar_resultados(res)


if __name__ == "__main__":
    main() 