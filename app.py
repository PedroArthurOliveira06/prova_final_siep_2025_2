import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import shap
import joblib
import os
from datetime import datetime

# Bibliotecas de ML (Rigor Técnico Mantido)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, RobustScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ---------------------------------------------------------
# 1. CONFIGURAÇÃO DA PÁGINA
# ---------------------------------------------------------
st.set_page_config(
    page_title="CrediFast | SIEP UnB 2025.2",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# 2. IDENTIDADE VISUAL (CSS)
# ---------------------------------------------------------
st.markdown("""
    <style>
    /* Fonte e Cores Gerais */
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;700&display=swap');
    
    html, body, [class*="css"]  {
        font-family: 'Roboto', sans-serif;
    }
    
    /* Header Estilizado */
    .header-container {
        background: linear-gradient(90deg, #4b6cb7 0%, #182848 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    
    /* Cards de Métricas */
    .kpi-card {
        background-color: #ffffff;
        border-left: 5px solid #6c5ce7;
        padding: 20px;
        border-radius: 8px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.05);
        text-align: center;
        transition: transform 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-5px);
    }
    .kpi-title {
        font-size: 0.9rem;
        color: #636e72;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .kpi-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2d3436;
    }
    
    /* Botões */
    .stButton>button {
        background-color: #6c5ce7;
        color: white;
        border-radius: 6px;
        border: none;
        font-weight: 600;
        text-transform: uppercase;
    }
    .stButton>button:hover {
        background-color: #a29bfe;
        color: white;
    }
    
    /* Abas (Tab Headers) - CORRIGIDO PARA MELHOR VISIBILIDADE */
    .stTabs [data-baseweb="tab-list"] {
        gap: 3px;
        background-color: transparent;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: #dfe6e9; /* Cinza mais escuro para contraste */
        color: #636e72; /* Texto escuro */
        border-radius: 6px 6px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 500;
        border: 1px solid #ced6e0;
        border-bottom: none;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #b2bec3; /* Efeito hover */
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        border-top: 4px solid #6c5ce7 !important;
        color: #6c5ce7 !important;
        font-weight: bold !important;
        border-bottom: 1px solid #ffffff; /* Conectar com o conteúdo */
    }
    </style>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# 3. HEADER & BARRA LATERAL
# ---------------------------------------------------------

st.markdown("""
<div class="header-container">
    <h1 style="margin:0; font-size: 2.2rem;">CrediFast <span style="font-weight:300; font-size: 1.5rem;">| Sistemas de Informação</span></h1>
    <p style="margin:0; opacity: 0.8;">Sistema Avançado de Concessão de Crédito e Gestão de Risco</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Parâmetros do Sistema")
    
    uploaded_file = st.file_uploader("Importar Base de Dados (.csv)", type="csv")
    
    st.markdown("---")
    st.markdown("### 🎚️ Calibragem de Risco")
    risk_threshold = st.slider("Ponto de Corte (Threshold)", 0.0, 1.0, 0.45, 0.01)
    
    st.info(f"""
    **Status Atual:**
    Cortes acima de **{risk_threshold:.0%}** acionam negativa automática.
    """)
    
    st.markdown("---")
    st.markdown("### Autor")
    st.markdown("""
    **Autor:** Pedro Arthur Santos Oliveira  
    **Matrícula:** 231036069  
    """)

# ---------------------------------------------------------
# 4. FUNÇÕES DE ETL & ML (Backend)
# ---------------------------------------------------------

@st.cache_data
def ingest_data(file):
    """Ingestão e saneamento inicial dos dados."""
    if file is not None:
        df = pd.read_csv(file)
    elif os.path.exists("credit_risk_dataset.csv"):
        df = pd.read_csv("credit_risk_dataset.csv")
    else:
        return None
    
    # Tratamento de regras de negócio (Data Quality)
    if 'person_age' in df.columns:
        df = df[df['person_age'] < 90] # Filtro de idade plausível
    if 'person_emp_length' in df.columns:
        # Experiência não pode ser maior que idade - 14 anos
        df = df[df['person_emp_length'] < (df['person_age'] - 14)]
        
    return df

@st.cache_resource
def build_predictive_engine(df):
    """
    Constrói o motor preditivo usando arquitetura XGBoost + SMOTE.
    """
    if 'loan_status' not in df.columns: return None
        
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    
    # Definição de Tipos de Dados
    num_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    # Estratégia para dados assimétricos (Log-Transform)
    skewed_features = ['person_income', 'loan_amnt']
    normal_features = [c for c in num_features if c not in skewed_features]
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Pipelines de Engenharia de Features
    pipe_log = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log_transform', FunctionTransformer(np.log1p, validate=False)),
        ('scaler', RobustScaler()) # RobustScaler lida melhor com outliers remanescentes
    ])
    
    pipe_num = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    pipe_cat = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer([
        ('trans_log', pipe_log, skewed_features),
        ('trans_norm', pipe_num, normal_features),
        ('trans_cat', pipe_cat, cat_features)
    ])
    
    # Pipeline Final (Motor de Inferência)
    full_pipeline = ImbPipeline([
        ('preprocessing', preprocessor),
        ('balancing', SMOTE(random_state=42)),
        ('model', XGBClassifier(
            n_estimators=120,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric='logloss',
            scale_pos_weight=4, # Peso agressivo para classe minoritária
            random_state=42,
            n_jobs=-1
        ))
    ])
    
    # Fit
    full_pipeline.fit(X_train, y_train)
    
    # Métricas de Validação
    y_prob = full_pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    
    # Extração de Metadados para Explainability
    try:
        cat_names = full_pipeline.named_steps['preprocessing'].named_transformers_['trans_cat']['encoder'].get_feature_names_out(cat_features)
        feat_names = np.concatenate([skewed_features, normal_features, cat_names])
    except:
        feat_names = [f"Var_{i}" for i in range(X_test.shape[1])]
        
    return full_pipeline, auc, X_test, y_test, feat_names

# ---------------------------------------------------------
# 5. ORQUESTRAÇÃO
# ---------------------------------------------------------

data_df = ingest_data(uploaded_file)

if data_df is None:
    st.warning("⚠️ Nenhuma base de dados conectada.")
    st.markdown("Por favor, realize o upload do arquivo `credit_risk_dataset.csv` no menu lateral para inicializar o sistema.")
    st.stop()

# Execução do Pipeline (Com feedback visual)
with st.spinner('Inicializando Motor Neural de Crédito...'):
    model_engine, model_auc, X_test_raw, y_test_raw, feature_names = build_predictive_engine(data_df)

# Pré-processar dados de teste para uso em SHAP/Cluster (bypass do pipeline interno)
X_test_transformed = model_engine.named_steps['preprocessing'].transform(X_test_raw)

# ---------------------------------------------------------
# 6. INTERFACE DO USUÁRIO (FRONTEND)
# ---------------------------------------------------------

# Layout de Abas Reorganizado (Fluxo de Trabalho: Operação -> Estratégia -> Auditoria)
tab_ops, tab_bi, tab_audit, tab_adv = st.tabs([
    "🚀 Motor de Decisão", 
    "📈 Panorama da Carteira", 
    "🛡️ Backtesting & Auditoria", 
    "🔬 Micro-Segmentação"
])

# --- ABA 1: MOTOR DE DECISÃO (Simulador) ---
with tab_ops:
    st.markdown("#### 📝 Análise de Proposta Individual")
    st.markdown("Insira os dados do proponente para análise de risco em tempo real.")
    
    with st.container(): # Container visual clean
        col_form, col_result = st.columns([1.2, 1])
        
        with col_form:
            with st.form("credit_form"):
                st.markdown("**Dados Pessoais & Financeiros**")
                c1, c2 = st.columns(2)
                age = c1.number_input("Idade", 18, 90, 28)
                income = c2.number_input("Renda Anual Bruta", 5000, 2000000, 65000, step=1000)
                
                st.markdown("**Dados da Operação**")
                c3, c4 = st.columns(2)
                amnt = c3.number_input("Valor Solicitado", 500, 50000, 12000, step=500)
                rate = c4.number_input("Taxa de Juros (%)", 1.0, 25.0, 8.5, step=0.1)
                
                st.markdown("**Perfil de Crédito**")
                c5, c6 = st.columns(2)
                emp_len = c5.number_input("Anos de Experiência", 0.0, 50.0, 3.0)
                cred_hist = c6.number_input("Tempo de Histórico (Anos)", 0, 40, 4)
                
                c7, c8 = st.columns(2)
                home = c7.selectbox("Tipo de Moradia", ['MORTGAGE', 'RENT', 'OWN', 'OTHER'])
                intent = c8.selectbox("Finalidade", ['EDUCATION', 'MEDICAL', 'VENTURE', 'PERSONAL', 'HOMEIMPROVEMENT', 'DEBTCONSOLIDATION'])
                
                c9, c10 = st.columns(2)
                grade = c9.selectbox("Rating Externo", ['A', 'B', 'C', 'D', 'E', 'F', 'G'])
                default = c10.selectbox("Restrição no CPF?", ['N', 'Y'])
                
                # Botão de Ação
                submit_analise = st.form_submit_button("⚡ Executar Análise de Risco")
        
        with col_result:
            if submit_analise:
                # Engenharia de Feature em tempo real
                loan_pct = amnt / income if income > 0 else 0
                
                input_payload = pd.DataFrame({
                    'person_age': [age], 'person_income': [income], 
                    'person_home_ownership': [home], 'person_emp_length': [emp_len],
                    'loan_intent': [intent], 'loan_grade': [grade], 'loan_amnt': [amnt],
                    'loan_int_rate': [rate], 'loan_percent_income': [loan_pct],
                    'cb_person_default_on_file': [default], 
                    'cb_person_cred_hist_length': [cred_hist]
                })
                
                # Inferência
                prob_default = model_engine.predict_proba(input_payload)[0][1]
                is_approved = prob_default < risk_threshold
                
                # Exibição do Score
                st.markdown("### Parecer do Motor:")
                
                if is_approved:
                    st.success(f"## ✅ APROVADO")
                    st.markdown(f"**Probabilidade de Default:** {prob_default:.2%}")
                    st.progress(float(prob_default))
                else:
                    st.error(f"## 🚫 RECUSADO")
                    st.markdown(f"**Probabilidade de Default:** {prob_default:.2%}")
                    st.progress(float(prob_default))
                    st.caption("Motivo: Risco calculado excede a política de crédito atual.")

                # Explicabilidade (XAI)
                st.markdown("---")
                st.markdown("**Fatores de Influência (SHAP):**")
                
                # Transformação e Cálculo SHAP
                input_trans = model_engine.named_steps['preprocessing'].transform(input_payload)
                explainer = shap.TreeExplainer(model_engine.named_steps['model'])
                shap_vals = explainer(input_trans)
                shap_vals.feature_names = feature_names # Reinjetar nomes
                
                # Plot Estático limpo
                fig_shap, ax = plt.subplots(figsize=(6, 4))
                shap.plots.waterfall(shap_vals[0], max_display=7, show=False)
                st.pyplot(fig_shap)

# --- ABA 2: PANORAMA (BI) ---
with tab_bi:
    st.markdown("#### 📈 Visão Consolidada da Carteira")
    
    # KPIs Estilizados
    k1, k2, k3, k4 = st.columns(4)
    
    k1.markdown(f"""<div class="kpi-card"><div class="kpi-title">Clientes Ativos</div><div class="kpi-value">{len(data_df):,}</div></div>""", unsafe_allow_html=True)
    k2.markdown(f"""<div class="kpi-card"><div class="kpi-title">Volume Total (R$)</div><div class="kpi-value">{data_df['loan_amnt'].sum()/1e6:.1f}M</div></div>""", unsafe_allow_html=True)
    k3.markdown(f"""<div class="kpi-card"><div class="kpi-title">Taxa Inadimplência</div><div class="kpi-value">{data_df['loan_status'].mean():.1%}</div></div>""", unsafe_allow_html=True)
    k4.markdown(f"""<div class="kpi-card"><div class="kpi-title">Exposição Média</div><div class="kpi-value">R$ {data_df['loan_amnt'].mean():.0f}</div></div>""", unsafe_allow_html=True)
    
    st.markdown("---")
    
    row1_col1, row1_col2 = st.columns(2)
    
    with row1_col1:
        st.markdown("**Composição da Carteira por Status**")
        # Donut Chart Moderno
        fig_donut = px.pie(data_df, names='loan_status', hole=0.6, 
                           color_discrete_sequence=px.colors.sequential.Viridis_r)
        fig_donut.update_traces(textinfo='percent+label')
        fig_donut.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
        st.plotly_chart(fig_donut, use_container_width=True)
        
    with row1_col2:
        st.markdown("**Correlação: Renda vs Valor Solicitado**")
        # Scatter Moderno
        fig_scatter = px.scatter(data_df, x='person_income', y='loan_amnt', color='loan_status',
                                 log_x=True, color_continuous_scale='Bluered_r', opacity=0.6,
                                 labels={'person_income': 'Renda (Log)', 'loan_amnt': 'Valor Empréstimo'})
        fig_scatter.update_layout(margin=dict(t=20, b=20, l=0, r=0))
        st.plotly_chart(fig_scatter, use_container_width=True)

# --- ABA 3: AUDITORIA (Métricas) ---
with tab_audit:
    st.markdown("#### 🛡️ Performance do Algoritmo")
    
    metric_col, conf_col = st.columns([1, 1.5])
    
    # Backtesting
    y_test_pred = (model_engine.predict_proba(X_test_raw)[:, 1] > risk_threshold).astype(int)
    cm = confusion_matrix(y_test_raw, y_test_pred)
    
    with metric_col:
        st.markdown(f"""
        <div style="background-color:#2d3436; color:white; padding:15px; border-radius:10px;">
            <h2 style="color:white; margin:0;">AUC-ROC: {model_auc:.4f}</h2>
            <p style="opacity:0.8; margin:0;">Capacidade de Discriminação Global</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.write("")
        st.markdown("**Métricas Detalhadas (Test Set):**")
        results = {
            "Precisão": precision_score(y_test_raw, y_test_pred),
            "Recall (Sensibilidade)": recall_score(y_test_raw, y_test_pred),
            "F1-Score": f1_score(y_test_raw, y_test_pred)
        }
        st.dataframe(pd.DataFrame(results, index=[0]).T.style.format("{:.2%}"))
        
    with conf_col:
        st.markdown("**Matriz de Confusão**")
        fig_cm, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Purples', cbar=False, 
                    annot_kws={'size': 14, 'weight': 'bold'})
        ax.set_ylabel('Real', fontsize=10)
        ax.set_xlabel('Predito Pelo Modelo', fontsize=10)
        ax.set_xticklabels(['Bom Pagador', 'Default'])
        ax.set_yticklabels(['Bom Pagador', 'Default'])
        st.pyplot(fig_cm)
        
        cost = (cm[0][1] * 1) + (cm[1][0] * 5)
        st.caption(f"Custo Financeiro da Matriz (Peso 5:1): {cost} unidades monetárias.")

# --- ABA 4: MICRO-SEGMENTAÇÃO ---
with tab_adv:
    st.markdown("#### 🔬 Clustering e Detecção de Anomalias")
    st.info("Utilizando algoritmos não-supervisionados (PCA + KMeans + Isolation Forest) para identificar padrões ocultos na base.")
    
    # Amostragem para performance
    if len(X_test_transformed) > 3000:
        idx = np.random.choice(X_test_transformed.shape[0], 3000, replace=False)
        X_sample = X_test_transformed[idx]
        # Correção aplicada: uso de .loc e .iloc corretamente
        cluster_data = data_df.loc[y_test_raw.index].iloc[idx].copy() 
    else:
        X_sample = X_test_transformed
        cluster_data = data_df.loc[y_test_raw.index].copy()

    # Redução de Dimensionalidade
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_sample)
    
    # Clustering
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X_sample)
    
    # Outliers
    iso = IsolationForest(contamination=0.02, random_state=42)
    outliers = iso.fit_predict(X_sample)
    
    # DataFrame Visual
    df_viz = pd.DataFrame(X_pca, columns=['Dim1', 'Dim2'])
    df_viz['Cluster'] = clusters.astype(str)
    df_viz['Tipo'] = np.where(outliers == -1, 'Anomalia', 'Normal')
    
    cl1, cl2 = st.columns(2)
    
    with cl1:
        st.markdown("**Perfis de Risco (Clusters)**")
        fig_cl = px.scatter(df_viz, x='Dim1', y='Dim2', color='Cluster',
                            title="Segmentação PCA", template="plotly_white",
                            color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig_cl, use_container_width=True)
        
    with cl2:
        st.markdown("**Detecção de Fraude/Anomalia**")
        fig_out = px.scatter(df_viz, x='Dim1', y='Dim2', color='Tipo',
                             title="Isolation Forest Hits", template="plotly_white",
                             color_discrete_map={'Normal': '#dfe6e9', 'Anomalia': '#d63031'})
        st.plotly_chart(fig_out, use_container_width=True)