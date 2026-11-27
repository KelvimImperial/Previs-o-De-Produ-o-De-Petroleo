import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Configuração da página
st.set_page_config(
    page_title="Sistema de previsão de produção de petróleo",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado para melhor aparência
st.markdown("""
<style>
    .main > div {
        padding-top: 2rem;
    }
    .stMetric {
        background-color: #f0f2f6;
        border: 1px solid #e1e5ea;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
    .metric-container {
        display: flex;
        justify-content: space-around;
        margin: 1rem 0;
    }
    .performance-metrics {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

class OilProductionForecaster:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_scalers = {}
        self.training_history = None
        self.forecast_mode = "univariate"  # ou "multivariate"
        
    def prepare_data(self, df, target_col, feature_cols, lookback_days, forecast_mode="univariate"):
        """Prepara os dados para o treino LSTM com diferentes modos de previsão"""
        self.forecast_mode = forecast_mode
        
        if forecast_mode == "univariate":
            # Usa apenas a produção de petróleo (mais estável)
            self.scaler = MinMaxScaler()
            scaled_data = self.scaler.fit_transform(df[[target_col]])
            
            # Cria sequências para previsão univariada
            X, y = [], []
            for i in range(lookback_days, len(scaled_data)):
                X.append(scaled_data[i-lookback_days:i, 0])
                y.append(scaled_data[i, 0])
            
            return np.array(X).reshape(-1, lookback_days, 1), np.array(y)
        
        else:
            # Abordagem multivariada (original)
            self.scaler = MinMaxScaler()
            scaled_target = self.scaler.fit_transform(df[[target_col]])
            
            scaled_features = []
            for col in feature_cols:
                if col != target_col:
                    scaler = MinMaxScaler()
                    self.feature_scalers[col] = scaler
                    scaled_col = scaler.fit_transform(df[[col]])
                    scaled_features.append(scaled_col)
            
            # Combina todas as variáveis
            if scaled_features:
                X_data = np.concatenate([scaled_target] + scaled_features, axis=1)
            else:
                X_data = scaled_target
            
            # Cria sequências
            X, y = [], []
            for i in range(lookback_days, len(X_data)):
                X.append(X_data[i-lookback_days:i])
                y.append(scaled_target[i, 0])  # Prevê apenas a produção de petróleo
            
            return np.array(X), np.array(y)
    
    def build_model(self, input_shape, lstm_units=50, learning_rate=0.001):
        """Constrói o modelo LSTM otimizado para o modo de previsão"""
        if self.forecast_mode == "univariate":
            # Modelo mais simples para previsão univariada
            model = Sequential([
                LSTM(lstm_units, return_sequences=True, input_shape=input_shape),
                Dropout(0.2),
                LSTM(lstm_units//2, return_sequences=False),
                Dropout(0.2),
                Dense(25, activation='relu'),
                Dense(1)
            ])
        else:
            # Modelo mais complexo para multivariada
            model = Sequential([
                LSTM(lstm_units, return_sequences=True, input_shape=input_shape),
                Dropout(0.2),
                LSTM(lstm_units//2, return_sequences=False),
                Dropout(0.2),
                Dense(25, activation='relu'),
                Dropout(0.1),
                Dense(1)
            ])
        
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='mse',
            metrics=['mae']
        )
        return model
    
    def train_model(self, X_train, y_train, epochs=50, batch_size=32, validation_split=0.2):
        """Treina o modelo LSTM"""
        input_shape = (X_train.shape[1], X_train.shape[2])
        self.model = self.build_model(input_shape)
        
        # Callbacks para melhor treino
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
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
    
    def predict(self, X):
        """Faz previsões"""
        predictions = self.model.predict(X, verbose=0)
        return self.scaler.inverse_transform(predictions)
    
    def forecast_future_univariate(self, last_sequence, days_ahead):
        """Gera previsões futuras com a abordagem univariada (mais estável)"""
        forecast = []
        current_sequence = last_sequence.copy()
        
        for _ in range(days_ahead):
            # Prevê o próximo valor
            pred = self.model.predict(current_sequence.reshape(1, -1, 1), verbose=0)
            
            # Guarda a previsão (desnormalizada)
            forecast_value = self.scaler.inverse_transform(pred.reshape(-1, 1))[0, 0]
            forecast.append(max(0, forecast_value))
            
            # Atualiza a sequência (adiciona a previsão, remove o valor mais antigo)
            current_sequence = np.append(current_sequence[1:], pred[0, 0])
        
        return np.array(forecast)
    
    def forecast_future_multivariate(self, last_sequence, days_ahead, feature_cols, df):
        """Gera previsões futuras com tratamento adequado das variáveis"""
        forecast = []
        current_sequence = last_sequence.copy()
        
        # Calcula tendências das variáveis a partir dos dados recentes
        recent_data = df[feature_cols].tail(60).ffill()
        feature_trends = {}
        
        for col in feature_cols[1:]:  # Ignora a produção de petróleo
            if col in recent_data.columns and len(recent_data[col].dropna()) > 10:
                # Calcula a tendência por regressão linear
                values = recent_data[col].dropna().values
                x = np.arange(len(values))
                if len(values) > 1:
                    trend = np.polyfit(x, values, 1)[0]  # Tendência linear
                    feature_trends[col] = trend
                else:
                    feature_trends[col] = 0
            else:
                feature_trends[col] = 0
        
        for day in range(days_ahead):
            # Prevê o próximo valor da produção de petróleo
            pred = self.model.predict(current_sequence.reshape(1, *current_sequence.shape), verbose=0)
            
            # Guarda a previsão (apenas produção de petróleo, desnormalizada)
            forecast_value = self.scaler.inverse_transform(pred.reshape(-1, 1))[0, 0]
            forecast.append(max(0, forecast_value))
            
            # Cria a próxima sequência de entrada com valores realistas
            next_features = np.zeros((1, len(feature_cols)))
            next_features[0, 0] = pred[0, 0]  # Produção prevista (normalizada)
            
            # Para as outras variáveis, usa previsão baseada em tendência
            for i, col in enumerate(feature_cols[1:], 1):
                if col in self.feature_scalers and col in feature_trends:
                    # Último valor real conhecido
                    last_actual = recent_data[col].iloc[-1]
                    
                    # Projeta com a tendência, com amortecimento
                    dampening = 0.95 ** day  # Reduz o impacto da tendência ao longo do tempo
                    projected_value = last_actual + (feature_trends[col] * day * dampening)
                    
                    # Adiciona algum ruído realista
                    noise = np.random.normal(0, recent_data[col].std() * 0.02)
                    projected_value += noise
                    
                    # Normaliza com o escalador apropriado
                    scaler = self.feature_scalers[col]
                    normalized_value = scaler.transform([[projected_value]])[0, 0]
                    next_features[0, i] = np.clip(normalized_value, 0, 1)
                else:
                    # Usa o último valor conhecido com ligeiro decaimento
                    decay_factor = 0.999 ** day
                    next_features[0, i] = current_sequence[-1, i] * decay_factor
            
            # Atualiza a sequência (remove o mais antigo, adiciona o mais recente)
            current_sequence = np.vstack([current_sequence[1:], next_features])
        
        return np.array(forecast)
    
    def forecast_future(self, last_sequence, days_ahead, feature_cols=None, df=None):
        """Método principal de previsão que escolhe a abordagem adequada"""
        if self.forecast_mode == "univariate":
            return self.forecast_future_univariate(last_sequence, days_ahead)
        else:
            return self.forecast_future_multivariate(last_sequence, days_ahead, feature_cols, df)

def calculate_metrics(actual, predicted):
    """Calcula as métricas de desempenho com tratamento de erros"""
    # Garante que são arrays numpy
    actual = np.array(actual)
    predicted = np.array(predicted)
    
    # Remove valores NaN ou infinitos
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual_clean = actual[mask]
    predicted_clean = predicted[mask]
    
    if len(actual_clean) == 0:
        return {'MSE': np.nan, 'RMSE': np.nan, 'MAE': np.nan, 'MAPE': np.nan}
    
    # Métricas básicas
    mse = mean_squared_error(actual_clean, predicted_clean)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual_clean, predicted_clean)
    
    # Cálculo do MAPE com tratamento de valores zero
    # Método 1: Excluir valores zero
    non_zero_mask = actual_clean != 0
    if np.sum(non_zero_mask) > 0:
        mape_values = np.abs((actual_clean[non_zero_mask] - predicted_clean[non_zero_mask]) / actual_clean[non_zero_mask])
        mape = np.mean(mape_values) * 100
    else:
        # Se todos os valores reais forem zero, usa o MAPE simétrico
        mape = np.mean(np.abs(actual_clean - predicted_clean) / (np.abs(actual_clean) + np.abs(predicted_clean) + 1e-8)) * 100
    
    # Métricas adicionais para engenharia de petróleo
    # R-quadrado
    ss_res = np.sum((actual_clean - predicted_clean) ** 2)
    ss_tot = np.sum((actual_clean - np.mean(actual_clean)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # Erro Absoluto Escalado Médio (MASE) - útil para dados de produção
    if len(actual_clean) > 1:
        naive_forecast_error = np.mean(np.abs(np.diff(actual_clean)))
        mase = mae / naive_forecast_error if naive_forecast_error != 0 else np.nan
    else:
        mase = np.nan
    
    return {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2,
        'MASE': mase,
        'Data_Points': len(actual_clean)
    }

# Aplicação Streamlit principal
def main():
    st.title("🛢️ PetroForecast AI")
    st.markdown("### Painel Inteligente de Previsão da Produção de Petróleo")
    
    # Barra lateral para parâmetros
    st.sidebar.header("🔧 Configuração do Modelo")
    
    # Seleção do modo de previsão
    forecast_mode = st.sidebar.selectbox(
        "Modo de Previsão",
        ["univariate", "multivariate"],
        format_func=lambda x: "Univariado" if x == "univariate" else "Multivariado",
        help="Univariado: usa apenas o histórico de produção de petróleo (mais estável). Multivariado: usa várias variáveis (mais complexo)."
    )
    
    # Parâmetros do modelo
    lookback_days = st.sidebar.slider("Janela de Histórico (dias)", 7, 180, 60)
    forecast_days = st.sidebar.slider("Período de Previsão (dias)", 1, 180, 30)
    epochs = st.sidebar.slider("Épocas de Treino", 10, 200, 50)
    learning_rate = st.sidebar.selectbox("Taxa de Aprendizagem", [0.0001, 0.001, 0.01], index=1)
    lstm_units = st.sidebar.slider("Unidades LSTM", 10, 200, 50)
    
    # Seleção de variáveis
    st.sidebar.header("📊 Seleção de Variáveis")
    
    # Carregamento do ficheiro
    uploaded_file = st.file_uploader("Carregar CSV com Dados de Produção", type=['csv'])
    
    if uploaded_file is not None:
        # Carregar dados
        try:
            df = pd.read_csv(uploaded_file)
            
            # Pré-processamento dos dados
            df['DATEPRD'] = pd.to_datetime(df['DATEPRD'], format='%d-%b-%y')
            df = df.sort_values('DATEPRD').reset_index(drop=True)
            
            # Mostrar informações dos dados
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📅 Total de Registos", len(df))
            with col2:
                st.metric("🗓️ Intervalo de Datas", f"{(df['DATEPRD'].max() - df['DATEPRD'].min()).days} dias")
            with col3:
                production_days = len(df[df['BORE_OIL_VOL'] > 0])
                st.metric("⚡ Dias de Produção", f"{production_days} ({production_days/len(df)*100:.1f}%)")
            with col4:
                st.metric("📈 Produção Média", f"{df['BORE_OIL_VOL'].mean():.0f} bbl/dia")
            
            # Seleção de variáveis
            available_features = [
                'BORE_OIL_VOL',
                'ON_STREAM_HRS',
                'AVG_DOWNHOLE_PRESSURE',
                'AVG_DOWNHOLE_TEMPERATURE',
                'AVG_WHP_P',
                'AVG_CHOKE_SIZE_P',
                'Total Water Injection'
            ]
            
            # Filtra as variáveis disponíveis conforme o conjunto de dados
            available_features = [f for f in available_features if f in df.columns]
            
            selected_features = st.sidebar.multiselect(
                "Selecionar Variáveis",
                available_features,
                default=['BORE_OIL_VOL', 'AVG_DOWNHOLE_PRESSURE', 'AVG_WHP_P', 'Total Water Injection']
            )
            
            if 'BORE_OIL_VOL' not in selected_features:
                selected_features = ['BORE_OIL_VOL'] + selected_features
            
            # Visualização dos dados
            st.header("📊 Exploração dos Dados")
            
            # Série temporal da produção
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['DATEPRD'],
                y=df['BORE_OIL_VOL'],
                mode='lines',
                name='Produção de Petróleo',
                line=dict(color='#667eea', width=2)
            ))
            fig.update_layout(
                title="Produção Histórica de Petróleo",
                xaxis_title="Data",
                yaxis_title="Produção (bbl/dia)",
                height=400
            )
            st.plotly_chart(fig, width='stretch')
            
            # Correlação entre variáveis
            if len(selected_features) > 1:
                corr_data = df[selected_features].corr()
                fig_corr = px.imshow(
                    corr_data,
                    title="Matriz de Correlação das Variáveis",
                    color_continuous_scale='RdBu_r',
                    aspect='auto'
                )
                fig_corr.update_layout(height=400)
                st.plotly_chart(fig_corr, width='stretch')
            
            # Secção de treino do modelo
            st.header("🤖 Treino do Modelo e Previsão")
            
            if st.button("🚀 Treinar Modelo LSTM e Gerar Previsão", type="primary"):
                with st.spinner("A treinar o modelo LSTM... Isto pode demorar alguns minutos."):
                    try:
                        # Preparar dados
                        forecaster = OilProductionForecaster()
                        
                        # Filtra linhas com valores em falta e produção zero para o treino
                        # Mantém alguns zeros para modelação realista, mas garante dados não nulos suficientes
                        production_data = df[df['BORE_OIL_VOL'] > 0].copy()  # Dias com produção
                        zero_production = df[df['BORE_OIL_VOL'] == 0].copy()  # Dias sem produção
                        
                        # Se existirem ambos os tipos, combina-os com mais peso nos dias de produção
                        if len(production_data) > lookback_days + 50 and len(zero_production) > 0:
                            # Usa 90% de dias com produção e 10% de dias com zero
                            n_zeros = min(len(zero_production), len(production_data) // 9)
                            zero_sample = zero_production.sample(n=n_zeros, random_state=42) if n_zeros > 0 else pd.DataFrame()
                            clean_df = pd.concat([production_data, zero_sample]).sort_values('DATEPRD').reset_index(drop=True)
                        else:
                            # Usa apenas dias com produção se não houver dados suficientes
                            clean_df = production_data.copy()
                        
                        # Verificação final das variáveis selecionadas
                        clean_df = clean_df[selected_features].dropna()
                        
                        if len(clean_df) < lookback_days + 50:
                            st.error(f"❌ Dados insuficientes após a limpeza. São necessários pelo menos {lookback_days + 50} registos, mas existem {len(clean_df)}.")
                            st.info("💡 Tente reduzir a janela de histórico ou verifique a qualidade dos dados.")
                            return
                        
                        # Preparar dados de treino
                        X, y = forecaster.prepare_data(clean_df, 'BORE_OIL_VOL', selected_features, lookback_days, forecast_mode)
                        
                        # Dividir os dados
                        split_idx = int(len(X) * 0.8)
                        X_train, X_test = X[:split_idx], X[split_idx:]
                        y_train, y_test = y[:split_idx], y[split_idx:]
                        
                        # Treinar o modelo
                        history = forecaster.train_model(X_train, y_train, epochs=epochs)
                        
                        # Fazer previsões
                        train_pred = forecaster.predict(X_train)
                        test_pred = forecaster.predict(X_test)
                        
                        # Calcular métricas
                        train_metrics = calculate_metrics(
                            forecaster.scaler.inverse_transform(y_train.reshape(-1, 1)).flatten(),
                            train_pred.flatten()
                        )
                        test_metrics = calculate_metrics(
                            forecaster.scaler.inverse_transform(y_test.reshape(-1, 1)).flatten(),
                            test_pred.flatten()
                        )
                        
                        # Gerar previsão futura
                        if forecast_mode == "univariate":
                            last_sequence = X[-1].flatten()  # Para univariada, achata para 1D
                            future_forecast = forecaster.forecast_future(last_sequence, forecast_days)
                        else:
                            last_sequence = X[-1]
                            future_forecast = forecaster.forecast_future(last_sequence, forecast_days, selected_features, clean_df)
                        
                        # Guardar informação adicional no estado da sessão
                        st.session_state.forecaster = forecaster
                        st.session_state.forecast = future_forecast
                        st.session_state.test_metrics = test_metrics
                        st.session_state.history = history
                        st.session_state.df = df
                        st.session_state.clean_df = clean_df
                        st.session_state.test_pred = test_pred
                        st.session_state.y_test = y_test
                        st.session_state.forecast_mode = forecast_mode
                        st.session_state.X_train = X_train  # Guardar dados de treino
                        st.session_state.y_train = y_train
                        st.session_state.lookback_days = lookback_days
                        
                        # Mensagem de sucesso com avaliação do desempenho
                        if test_metrics['RMSE'] < clean_df['BORE_OIL_VOL'].mean() * 0.2:
                            st.success(f"✅ Modelo treinado com sucesso! Bom desempenho: RMSE = {test_metrics['RMSE']:.1f} bbl/dia")
                        else:
                            st.warning(f"⚠️ Modelo treinado, mas o desempenho pode ser melhorado: RMSE = {test_metrics['RMSE']:.1f} bbl/dia. Tente ajustar os parâmetros.")
                        
                        # Informações adicionais
                        if test_metrics.get('MAPE', float('inf')) > 50:
                            st.info("💡 MAPE elevado detetado. Isto ocorre frequentemente com valores de produção baixos ou muitos dias a zero. Considere usar o RMSE e o MAE na avaliação.")
                        
                        if test_metrics.get('R2', 0) < 0.5:
                            st.info("💡 Um R² baixo sugere que o modelo tem dificuldade em captar os padrões. Tente: 1) Aumentar a janela de histórico, 2) Usar o modo univariado, 3) Mais épocas de treino.")
                        
                        st.success("✅ Treino do modelo concluído com sucesso!")
                        
                    except Exception as e:
                        st.error(f"❌ Erro durante o treino: {str(e)}")
                        st.exception(e)
            
            # Mostrar resultados se o modelo estiver treinado
            if 'forecaster' in st.session_state:
                st.header("📈 Resultados e Análise")
                
                # Métricas de desempenho
                col1, col2, col3, col4, col5 = st.columns(5)
                metrics = st.session_state.test_metrics
                
                with col1:
                    st.metric("RMSE", f"{metrics['RMSE']:.1f} bbl/dia")
                with col2:
                    st.metric("MAE", f"{metrics['MAE']:.1f} bbl/dia")
                with col3:
                    if 'R2' in metrics:
                        st.metric("R²", f"{metrics['R2']:.3f}")
                    else:
                        st.metric("R²", "N/D")
                with col4:
                    st.metric("Previsão Média", f"{np.mean(st.session_state.forecast):.0f} bbl/dia")
                
                # Calcular valores reais e previstos do teste (antes de serem usados)
                actual_test = st.session_state.forecaster.scaler.inverse_transform(
                    st.session_state.y_test.reshape(-1, 1)
                ).flatten()
                predicted_test = st.session_state.test_pred.flatten()
                
                # Visualização da previsão
                col1, col2 = st.columns(2)
                
                with col1:
                    # Gráfico histórico + previsão com datas corretas
                    fig = go.Figure()
                    
                    # Mostrar mais contexto histórico (últimos 6 meses ou 180 dias)
                    context_days = min(180, len(st.session_state.clean_df))
                    hist_data = st.session_state.clean_df.tail(context_days)
                    
                    # Dados históricos
                    if 'DATEPRD' in hist_data.columns:
                        hist_dates = hist_data['DATEPRD'].values
                        last_hist_date = hist_data['DATEPRD'].iloc[-1]
                    else:
                        # Alternativa: intervalo de datas se DATEPRD não estiver disponível
                        last_date = st.session_state.df['DATEPRD'].max()
                        hist_dates = pd.date_range(end=last_date, periods=len(hist_data), freq='D')
                        last_hist_date = hist_dates[-1]
                    
                    fig.add_trace(go.Scatter(
                        x=hist_dates,
                        y=hist_data['BORE_OIL_VOL'],
                        mode='lines',
                        name='Produção Histórica',
                        line=dict(color='#2E86AB', width=2),
                        hovertemplate='<b>Histórico</b><br>Data: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                    ))
                    
                    # Dados da previsão
                    forecast_dates = pd.date_range(start=last_hist_date + pd.Timedelta(days=1), periods=len(st.session_state.forecast), freq='D')
                    
                    fig.add_trace(go.Scatter(
                        x=forecast_dates,
                        y=st.session_state.forecast,
                        mode='lines+markers',
                        name='Previsão',
                        line=dict(color='#A23B72', width=3, dash='dash'),
                        marker=dict(size=5, color='#A23B72'),
                        hovertemplate='<b>Previsão</b><br>Data: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                    ))
                    
                    # Linha de ligação entre o histórico e a previsão
                    fig.add_trace(go.Scatter(
                        x=[last_hist_date, forecast_dates[0]],
                        y=[hist_data['BORE_OIL_VOL'].iloc[-1], st.session_state.forecast[0]],
                        mode='lines',
                        name='Transição',
                        line=dict(color='gray', width=1, dash='dot'),
                        showlegend=False,
                        hoverinfo='skip'
                    ))
                    
                    fig.update_layout(
                        title="Previsão da Produção de Petróleo",
                        xaxis_title="Data",
                        yaxis_title="Produção (bbl/dia)",
                        height=400,
                        hovermode='x unified',
                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1
                        )
                    )
                    
                    st.plotly_chart(fig, width='stretch')
                
                with col2:
                    # Ajuste histórico - Real vs Previsto ao longo do tempo
                    fig = go.Figure()
                    
                    # Usa simplesmente índices numéricos no eixo x
                    test_indices = np.arange(len(predicted_test))
                    
                    # Adicionar dados reais de teste
                    fig.add_trace(go.Scatter(
                        x=test_indices,
                        y=actual_test,
                        mode='lines+markers',
                        name='Produção Real',
                        line=dict(color='#2E86AB', width=2),
                        marker=dict(size=4),
                        hovertemplate='<b>Real</b><br>Índice: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                    ))
                    
                    # Adicionar dados previstos de teste
                    fig.add_trace(go.Scatter(
                        x=test_indices,
                        y=predicted_test,
                        mode='lines+markers',
                        name='Produção Prevista',
                        line=dict(color='#A23B72', width=2, dash='dash'),
                        marker=dict(size=4),
                        hovertemplate='<b>Previsto</b><br>Índice: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                    ))
                    
                    fig.update_layout(
                        title="Ajuste Histórico: Produção Real vs Prevista",
                        xaxis_title="Índice de Tempo",
                        yaxis_title="Produção de Petróleo (bbl/dia)",
                        height=400,
                        hovermode='x unified'
                    )
                    
                    st.plotly_chart(fig, width='stretch')
                
                # Gráfico de dispersão Real vs Previsto
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=actual_test,
                    y=predicted_test,
                    mode='markers',
                    name='Previsões de Teste',
                    marker=dict(color='#667eea', size=8, opacity=0.7),
                    hovertemplate='Real: %{x:.0f}<br>Previsto: %{y:.0f}<extra></extra>'
                ))
                
                # Linha de previsão perfeita
                min_val, max_val = min(actual_test), max(actual_test)
                fig.add_trace(go.Scatter(
                    x=[min_val, max_val],
                    y=[min_val, max_val],
                    mode='lines',
                    name='Previsão Perfeita',
                    line=dict(color='#f5576c', width=2, dash='dash'),
                    hoverinfo='skip'
                ))
                
                fig.update_layout(
                    title="Validação do Modelo: Real vs Previsto",
                    xaxis_title="Produção Real (bbl/dia)",
                    yaxis_title="Produção Prevista (bbl/dia)",
                    height=400
                )
                st.plotly_chart(fig, width='stretch')
                
                # Ajuste histórico completo
                st.subheader("📈 Ajuste Histórico Completo")
                
                # Gráfico completo de treino + teste
                fig_complete = go.Figure()
                
                # Previsões de treino para o ajuste histórico completo
                if hasattr(st.session_state, 'forecaster') and st.session_state.forecaster.model is not None:
                    try:
                        # Fazer previsões nos dados de treino
                        X_train = st.session_state.get('X_train')
                        y_train = st.session_state.get('y_train')
                        lookback_days = st.session_state.get('lookback_days', 60)
                        
                        if X_train is not None and y_train is not None:
                            train_pred = st.session_state.forecaster.predict(X_train)
                            train_actual = st.session_state.forecaster.scaler.inverse_transform(y_train.reshape(-1, 1)).flatten()
                            
                            # Dados de treino - reais
                            fig_complete.add_trace(go.Scatter(
                                x=np.arange(len(train_actual)),
                                y=train_actual,
                                mode='lines',
                                name='Treino - Real',
                                line=dict(color='#FFA500', width=2),  # Laranja
                                hovertemplate='<b>Treino Real</b><br>Índice: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                            ))
                            
                            # Dados de treino - previstos
                            fig_complete.add_trace(go.Scatter(
                                x=np.arange(len(train_pred.flatten())),
                                y=train_pred.flatten(),
                                mode='lines',
                                name='Treino - Previsto',
                                line=dict(color='#2E86AB', width=4, dash='dot'),  # Largura aumentada
                                hovertemplate='<b>Treino Previsto</b><br>Índice: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                            ))
                            
                            # Dados de teste - reais
                            fig_complete.add_trace(go.Scatter(
                                x=np.arange(len(train_actual), len(train_actual) + len(actual_test)),
                                y=actual_test,
                                mode='lines',
                                name='Teste - Real',
                                line=dict(color='#FFA500', width=2),  # Laranja
                                hovertemplate='<b>Teste Real</b><br>Índice: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                            ))
                            
                            # Dados de teste - previstos
                            fig_complete.add_trace(go.Scatter(
                                x=np.arange(len(train_actual), len(train_actual) + len(predicted_test)),
                                y=predicted_test,
                                mode='lines',
                                name='Teste - Previsto',
                                line=dict(color='#A23B72', width=4, dash='dot'),  # Largura aumentada
                                hovertemplate='<b>Teste Previsto</b><br>Índice: %{x}<br>Produção: %{y:.0f} bbl/dia<extra></extra>'
                            ))
                            
                            # Linha vertical para separar treino e teste
                            split_index = len(train_actual) - 1
                            fig_complete.add_vline(
                                x=split_index,
                                line_dash="dash",
                                line_color="gray",
                                annotation_text="Divisão Treino/Teste",
                                annotation_position="top"
                            )
                            
                            fig_complete.update_layout(
                                title="Ajuste Histórico Completo: Dados de Treino + Teste",
                                xaxis_title="Índice",
                                yaxis_title="Produção de Petróleo (bbl/dia)",
                                height=500,
                                hovermode='x unified',
                                legend=dict(
                                    orientation="h",
                                    yanchor="bottom",
                                    y=1.02,
                                    xanchor="right",
                                    x=1
                                )
                            )
                            
                            st.plotly_chart(fig_complete, width='stretch')
                        else:
                            st.info("Dados de treino não disponíveis para o gráfico de ajuste histórico completo.")
                    except Exception as e:
                        st.warning(f"Não foi possível criar o gráfico de ajuste histórico completo: {str(e)}")
                else:
                    st.info("Modelo não disponível para o ajuste histórico completo.")
                
                # Avaliação do desempenho do modelo
                st.header("📊 Avaliação do Desempenho do Modelo")
                
                # Avaliação imediata do modelo
                performance_level = "Excelente" if metrics['RMSE'] < np.mean(st.session_state.clean_df['BORE_OIL_VOL']) * 0.1 else \
                                  "Bom" if metrics['RMSE'] < np.mean(st.session_state.clean_df['BORE_OIL_VOL']) * 0.2 else \
                                  "Razoável" if metrics['RMSE'] < np.mean(st.session_state.clean_df['BORE_OIL_VOL']) * 0.3 else "Fraco"
                performance_color = {"Excelente": "🟢", "Bom": "🟡", "Razoável": "🟠", "Fraco": "🔴"}[performance_level]
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.markdown(f"""
                    <div style="padding: 1rem; background: rgba(46, 134, 171, 0.1); border-radius: 0.5rem; border-left: 4px solid #2E86AB;">
                        <h4>📊 Resumo do Desempenho do Modelo</h4>
                        <p><strong>Nível de Desempenho:</strong> {performance_color} {performance_level}</p>
                        <p><strong>RMSE:</strong> {metrics['RMSE']:.1f} bbl/dia ({metrics['RMSE']/np.mean(st.session_state.clean_df['BORE_OIL_VOL'])*100:.1f}% da produção média)</p>
                        <p><strong>MAE:</strong> {metrics['MAE']:.1f} bbl/dia</p>
                        <p><strong>R²:</strong> {metrics.get('R2', 0):.3f} ({'Bom ajuste' if metrics.get('R2', 0) > 0.7 else 'Ajuste moderado' if metrics.get('R2', 0) > 0.5 else 'Ajuste fraco'})</p>
                        <p><strong>MAPE:</strong> {metrics.get('MAPE', 0):.1f}%</p>
                        <p><strong>Pontos de Dados Utilizados:</strong> {metrics.get('Data_Points', 'N/D')} amostras de teste</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                with col2:
                    # Gráfico do histórico de treino
                    if hasattr(st.session_state, 'history') and st.session_state.history is not None:
                        history = st.session_state.history
                        fig_loss = go.Figure()
                        
                        epochs_range = range(1, len(history.history['loss']) + 1)
                        
                        fig_loss.add_trace(go.Scatter(
                            x=list(epochs_range),
                            y=history.history['loss'],
                            mode='lines',
                            name='Perda de Treino',
                            line=dict(color='#2E86AB', width=2)
                        ))
                        
                        if 'val_loss' in history.history:
                            fig_loss.add_trace(go.Scatter(
                                x=list(epochs_range),
                                y=history.history['val_loss'],
                                mode='lines',
                                name='Perda de Validação',
                                line=dict(color='#A23B72', width=2)
                            ))
                        
                        fig_loss.update_layout(
                            title="Progresso do Treino",
                            xaxis_title="Época",
                            yaxis_title="Perda",
                            height=300,
                            showlegend=True
                        )
                        st.plotly_chart(fig_loss, width='stretch')
                
                # Secção de recomendações
                st.markdown(f"""
                <div style="padding: 1.5rem; background: rgba(102, 126, 234, 0.1); border-radius: 0.8rem; margin: 1rem 0;">
                    <h4>💡 Recomendações de Otimização do Modelo</h4>
                    <div style="margin-top: 1rem;">
                """, unsafe_allow_html=True)
                
                # Gerar recomendações com base no desempenho
                recommendations = []
                
                if performance_level in ['Excelente', 'Bom']:
                    recommendations.append("✅ O modelo tem bom desempenho e está pronto para previsões de produção")
                    recommendations.append("🔄 Considere testar com diferentes horizontes de previsão para validar a consistência")
                else:
                    recommendations.append("⚠️ O desempenho do modelo pode ser melhorado")
                    
                if metrics.get('R2', 0) < 0.5:
                    recommendations.append("📈 R² baixo - Tente aumentar a janela de histórico ou usar variáveis mais relevantes")
                    recommendations.append("🔄 Considere mudar para o modo univariado para previsões mais estáveis")
                
                if metrics.get('MAPE', 0) > 50:
                    recommendations.append("📊 MAPE elevado - Concentre-se nas métricas RMSE e MAE para a avaliação")
                    recommendations.append("🎯 Considere filtrar os dias de produção zero no treino")
                
                if performance_level == 'Fraco':
                    recommendations.append("🔧 Tente ajustar os hiperparâmetros: aumentar as épocas, mudar a taxa de aprendizagem")
                    recommendations.append("📊 Verifique a qualidade dos dados e considere a engenharia de variáveis")
                    recommendations.append("🎯 Experimente diferentes arquiteturas LSTM")
                
                recommendations.append("💾 Guarde os parâmetros do modelo para uso e comparação futuros")
                recommendations.append("📈 Acompanhe a precisão das previsões ao longo do tempo e volte a treinar quando necessário")
                
                for rec in recommendations:
                    st.markdown(f"<p style='margin: 0.5rem 0;'>{rec}</p>", unsafe_allow_html=True)
                
                st.markdown("</div></div>", unsafe_allow_html=True)
                
                # Análise da importância das variáveis
                if len(selected_features) > 1:
                    st.subheader("🔍 Análise das Variáveis")
                    
                    # Calcular correlações básicas com a variável alvo
                    correlations = df[selected_features].corr()['BORE_OIL_VOL'].drop('BORE_OIL_VOL')
                    
                    fig_corr = go.Figure(data=go.Bar(
                        x=correlations.index,
                        y=correlations.values,
                        marker_color=['#2E86AB' if x >= 0 else '#A23B72' for x in correlations.values]
                    ))
                    
                    fig_corr.update_layout(
                        title="Correlação das Variáveis com a Produção de Petróleo",
                        xaxis_title="Variáveis",
                        yaxis_title="Coeficiente de Correlação",
                        height=400
                    )
                    st.plotly_chart(fig_corr, width='stretch')
                
                # Descarregar dados da previsão
                st.header("💾 Exportar Resultados")
                
                # Preparar o DataFrame da previsão
                last_date = df['DATEPRD'].max()
                forecast_dates = [last_date + timedelta(days=i+1) for i in range(forecast_days)]
                
                forecast_df = pd.DataFrame({
                    'Data': forecast_dates,
                    'Producao_Prevista_bbl_dia': st.session_state.forecast,
                    'Modelo_RMSE': metrics['RMSE'],
                    'Modelo_MAE': metrics['MAE'],
                    'Modelo_R2': metrics.get('R2', 0),
                    'Modelo_MAPE': metrics.get('MAPE', 0)
                })
                
                # Estatísticas resumidas
                summary_df = pd.DataFrame({
                    'Metrica': ['RMSE', 'MAE', 'R²', 'MAPE', 'Previsao_Media', 'Previsao_Minima', 'Previsao_Maxima'],
                    'Valor': [
                        metrics['RMSE'],
                        metrics['MAE'], 
                        metrics.get('R2', 0),
                        metrics.get('MAPE', 0),
                        np.mean(st.session_state.forecast),
                        np.min(st.session_state.forecast),
                        np.max(st.session_state.forecast)
                    ],
                    'Unidade': ['bbl/dia', 'bbl/dia', '-', '%', 'bbl/dia', 'bbl/dia', 'bbl/dia']
                })
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    csv_forecast = forecast_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Descarregar CSV da Previsão",
                        data=csv_forecast,
                        file_name=f"previsao_producao_petroleo_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )
                
                with col2:
                    csv_summary = summary_df.to_csv(index=False)
                    st.download_button(
                        label="📊 Descarregar CSV do Resumo",
                        data=csv_summary,
                        file_name=f"resumo_desempenho_modelo_{datetime.now().strftime('%Y%m%d')}.csv",
                        mime="text/csv"
                    )
                
                with col3:
                    # Exportação simples da configuração do modelo
                    config_data = {
                        'timestamp': datetime.now().isoformat(),
                        'forecast_mode': st.session_state.get('forecast_mode', 'univariate'),
                        'lookback_days': st.session_state.get('lookback_days', 60),
                        'lstm_units': lstm_units,
                        'learning_rate': learning_rate,
                        'epochs': epochs,
                        'features': selected_features,
                        'performance': {
                            'rmse': metrics['RMSE'],
                            'mae': metrics['MAE'],
                            'r2': metrics.get('R2', 0),
                            'mape': metrics.get('MAPE', 0)
                        }
                    }
                    
                    import json
                    config_json = json.dumps(config_data, indent=2)
                    st.download_button(
                        label="⚙️ Descarregar JSON da Configuração",
                        data=config_json,
                        file_name=f"configuracao_modelo_{datetime.now().strftime('%Y%m%d')}.json",
                        mime="application/json"
                    )

        except Exception as e:
            st.error(f"❌ Erro ao carregar os dados: {str(e)}")
            st.exception(e)
    
    else:
        st.info("👆 Carregue o ficheiro CSV com os dados de produção para começar.")
        
        # Formato de dados esperado
        st.markdown("""
        ### 📋 Formato de Dados Esperado
        
        O seu CSV deve conter colunas como:
        - **DATEPRD**: Data de produção (formato DD-MMM-AA)
        - **BORE_OIL_VOL**: Produção de petróleo (bbl/dia)
        - **AVG_DOWNHOLE_PRESSURE**: Pressão no fundo do poço
        - **AVG_WHP_P**: Pressão na cabeça do poço
        - **Total Water Injection**: Volumes de injeção de água
        - **ON_STREAM_HRS**: Horas de operação
        
        A ferramenta deteta e utiliza automaticamente as variáveis disponíveis para a previsão.
        """)

if __name__ == "__main__":
    main()