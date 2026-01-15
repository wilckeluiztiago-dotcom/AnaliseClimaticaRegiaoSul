# 🌡️ Modelo de Impacto Climático Econômico - Sul do Brasil

**Autor: Luiz Tiago Wilcke**  
*Estudante de Estatística*

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Descrição

Sistema avançado de modelagem econométrica que analisa o impacto das variáveis climáticas (temperatura, precipitação, umidade) sobre indicadores econômicos (produção agrícola, PIB, preços de commodities) para os três estados da região Sul do Brasil:

- 🔵 **Rio Grande do Sul (RS)**
- 🟢 **Santa Catarina (SC)**  
- 🟡 **Paraná (PR)**

## 🧮 Modelo Econométrico Principal

```
Yₜ = β₀ + β₁·Temperaturaₜ + β₂·Chuvaₜ₋₁ + β₃·t + β₄·Umidadeₜ + β₅·Geadaₜ + εₜ

εₜ = ρ·εₜ₋₁ + νₜ  (Autocorrelação AR(1))
```

### Extensões Avançadas:
- **VAR(p)**: Modelo vetorial autoregressivo para interdependências
- **GARCH(1,1)**: Volatilidade condicional heterocedástica
- **VECM**: Modelo de correção de erros para cointegração
- **Econometria Espacial**: SAR/SEM para dependência espacial

## 📁 Estrutura do Projeto

```
ModeloRiscoClimatico/
├── 📊 dados/                    # Coleta e processamento de dados
│   ├── coleta_temperatura.py
│   ├── coleta_precipitacao.py
│   ├── coleta_umidade.py
│   ├── coleta_producao_agricola.py
│   ├── coleta_pib.py
│   ├── coleta_preco_commodities.py
│   ├── preprocessamento.py
│   ├── normalizacao.py
│   ├── integracao.py
│   └── validacao.py
├── 📈 series_temporais/         # Modelos de séries temporais
│   ├── arima.py
│   ├── sarima.py
│   ├── garch.py
│   ├── var.py
│   ├── vecm.py
│   ├── decomposicao.py
│   ├── estacionariedade.py
│   ├── autocorrelacao.py
│   ├── previsao.py
│   └── diagnostico.py
├── 📉 modelos_lineares/         # Modelos de regressão
│   ├── ols.py
│   ├── gls.py
│   ├── wls.py
│   ├── ridge.py
│   ├── lasso.py
│   ├── elasticnet.py
│   ├── quantilica.py
│   ├── robusta.py
│   ├── panel.py
│   └── espacial.py
├── ⚠️ risco/                    # Índices de risco climático
│   ├── indice_seca.py
│   ├── indice_inundacao.py
│   ├── indice_geada.py
│   ├── indice_granizo.py
│   ├── vulnerabilidade.py
│   ├── exposicao.py
│   ├── capacidade_adaptativa.py
│   ├── risco_integrado.py
│   ├── cenarios.py
│   └── projecoes.py
├── 🎨 visualizacao/             # Gráficos e mapas
│   ├── graficos_series.py
│   ├── graficos_regressao.py
│   ├── graficos_risco.py
│   ├── graficos_comparativos.py
│   └── dashboard.py
├── 🔧 utils/                    # Utilitários
│   ├── constantes.py
│   ├── configuracao.py
│   ├── logger.py
│   ├── exportacao.py
│   └── estatisticas.py
├── 📷 graficos/                 # Gráficos gerados
├── 🗺️ mapas/                    # Mapas geográficos
├── 📋 resultados/               # Resultados numéricos
├── main.py                      # Módulo principal
├── requirements.txt
└── README.md
```

## 🚀 Instalação

```bash
# Clonar repositório
git clone https://github.com/seu-usuario/ModeloRiscoClimatico.git
cd ModeloRiscoClimatico

# Criar ambiente virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Instalar dependências
pip install -r requirements.txt
```

## 💻 Uso

```bash
# Executar modelo completo
python main.py

# Gerar apenas gráficos
python main.py --graficos

# Gerar apenas mapas
python main.py --mapas

# Exportar resultados
python main.py --exportar
```

## 📊 Fontes de Dados

| Fonte | Tipo de Dados | URL |
|-------|---------------|-----|
| **INMET** | Temperatura, Precipitação, Umidade | bdmep.inmet.gov.br |
| **IBGE/SIDRA** | PIB, Produção Agrícola | sidra.ibge.gov.br |
| **CEPEA/ESALQ** | Preços de Commodities | cepea.esalq.usp.br |
| **WorldClim** | Dados Climáticos Históricos | worldclim.org |

## 📈 Resultados Gerados

### Gráficos (30+)
- Séries temporais de variáveis climáticas
- Decomposição STL (Tendência, Sazonalidade, Resíduo)
- Funções ACF/PACF
- Diagnósticos de regressão
- Funções de impulso-resposta
- Mapas de calor de correlações

### Mapas Geográficos
- Mapa de risco de seca
- Mapa de risco de inundação
- Mapa de vulnerabilidade agrícola
- Mapa de risco climático integrado

### Resultados Numéricos
- Coeficientes dos modelos com 5 dígitos de precisão
- Estatísticas de teste (t, F, χ²)
- Intervalos de confiança (95%)
- Previsões h-passos à frente
- Métricas de performance (R², RMSE, MAE, MAPE)

## 🔬 Metodologia

### 1. Séries Temporais
- **ARIMA(p,d,q)**: Modelagem univariada com autocorrelação
- **SARIMA**: Extensão sazonal para padrões anuais
- **GARCH(1,1)**: Volatilidade condicional de preços
- **VAR(p)**: Interdependências multivariadas
- **VECM**: Cointegração de longo prazo

### 2. Modelos Lineares
- **OLS**: Mínimos quadrados ordinários
- **GLS**: Correção de autocorrelação (Cochrane-Orcutt)
- **Ridge/LASSO**: Regularização para multicolinearidade
- **Quantílica**: Análise de extremos climáticos
- **Espacial**: Dependência geográfica (SAR/SEM)

### 3. Índices de Risco
- **SPI**: Standardized Precipitation Index
- **Vulnerabilidade**: Índice socioeconômico
- **Exposição**: Frequência de eventos extremos
- **Risco Integrado**: Framework IPCC

## 📝 Licença

Este projeto está licenciado sob a MIT License.

## 👤 Autor

**Luiz Tiago Wilcke**

---

*Desenvolvido para análise de impacto climático-econômico na região Sul do Brasil*
