# -*- coding: utf-8 -*-
"""
Módulo de Constantes do Sistema
Modelo de Impacto Climático Econômico - Sul do Brasil
Autor: Luiz Tiago Wilcke
"""

import os
from pathlib import Path

# =============================================================================
# DIRETÓRIOS DO PROJETO
# =============================================================================

DIRETORIO_RAIZ = Path(__file__).parent.parent
DIRETORIO_DADOS = DIRETORIO_RAIZ / "dados"
DIRETORIO_GRAFICOS = DIRETORIO_RAIZ / "graficos"
DIRETORIO_MAPAS = DIRETORIO_RAIZ / "mapas"
DIRETORIO_RESULTADOS = DIRETORIO_RAIZ / "resultados"

# =============================================================================
# ESTADOS DO SUL DO BRASIL
# =============================================================================

ESTADOS = {
    'RS': {
        'nome': 'Rio Grande do Sul',
        'sigla': 'RS',
        'codigo_ibge': 43,
        'capital': 'Porto Alegre',
        'latitude': -30.0346,
        'longitude': -51.2177,
        'area_km2': 281748,
        'populacao': 11466630,
        'cor': '#1E88E5'  # Azul
    },
    'SC': {
        'nome': 'Santa Catarina',
        'sigla': 'SC',
        'codigo_ibge': 42,
        'capital': 'Florianópolis',
        'latitude': -27.5954,
        'longitude': -48.5480,
        'area_km2': 95736,
        'populacao': 7338473,
        'cor': '#43A047'  # Verde
    },
    'PR': {
        'nome': 'Paraná',
        'sigla': 'PR',
        'codigo_ibge': 41,
        'capital': 'Curitiba',
        'latitude': -25.4290,
        'longitude': -49.2671,
        'area_km2': 199307,
        'populacao': 11597484,
        'cor': '#FDD835'  # Amarelo
    }
}

# =============================================================================
# CÓDIGOS DAS ESTAÇÕES METEOROLÓGICAS INMET
# =============================================================================

ESTACOES_INMET = {
    'RS': {
        'Porto Alegre': 'A801',
        'Pelotas': 'A802',
        'Santa Maria': 'A803',
        'Caxias do Sul': 'A840',
        'Passo Fundo': 'A839',
        'Uruguaiana': 'A826',
        'Bagé': 'A838',
        'Rio Grande': 'A804'
    },
    'SC': {
        'Florianópolis': 'A806',
        'Joinville': 'A863',
        'Blumenau': 'A807',
        'Chapecó': 'A862',
        'Lages': 'A865',
        'Criciúma': 'A808',
        'Itajaí': 'A864'
    },
    'PR': {
        'Curitiba': 'A807',
        'Londrina': 'A832',
        'Maringá': 'A833',
        'Foz do Iguaçu': 'A846',
        'Cascavel': 'A836',
        'Ponta Grossa': 'A860',
        'Guarapuava': 'A861'
    }
}

# =============================================================================
# CULTURAS AGRÍCOLAS PRINCIPAIS
# =============================================================================

CULTURAS = {
    'soja': {
        'nome': 'Soja',
        'codigo_ibge': 33,
        'unidade': 'toneladas',
        'ciclo_meses': [10, 11, 12, 1, 2, 3],  # Plantio: Out-Dez, Colheita: Jan-Mar
        'temperatura_ideal': (20, 30),  # °C
        'precipitacao_ideal': (450, 800)  # mm/ciclo
    },
    'milho': {
        'nome': 'Milho',
        'codigo_ibge': 36,
        'unidade': 'toneladas',
        'ciclo_meses': [9, 10, 11, 12, 1, 2],
        'temperatura_ideal': (18, 32),
        'precipitacao_ideal': (400, 600)
    },
    'trigo': {
        'nome': 'Trigo',
        'codigo_ibge': 39,
        'unidade': 'toneladas',
        'ciclo_meses': [4, 5, 6, 7, 8, 9],
        'temperatura_ideal': (15, 25),
        'precipitacao_ideal': (300, 500)
    },
    'arroz': {
        'nome': 'Arroz',
        'codigo_ibge': 31,
        'unidade': 'toneladas',
        'ciclo_meses': [10, 11, 12, 1, 2, 3],
        'temperatura_ideal': (22, 35),
        'precipitacao_ideal': (900, 1200)
    },
    'feijao': {
        'nome': 'Feijão',
        'codigo_ibge': 32,
        'unidade': 'toneladas',
        'ciclo_meses': [2, 3, 4, 5, 6],
        'temperatura_ideal': (15, 29),
        'precipitacao_ideal': (300, 500)
    }
}

# =============================================================================
# PARÂMETROS DO MODELO ECONOMÉTRICO
# =============================================================================

PARAMETROS_MODELO = {
    # Séries Temporais
    'arima_max_p': 5,
    'arima_max_d': 2,
    'arima_max_q': 5,
    'sarima_m': 12,  # Sazonalidade mensal
    'garch_p': 1,
    'garch_q': 1,
    'var_max_lags': 12,
    
    # Regularização
    'ridge_alpha_range': (0.001, 100),
    'lasso_alpha_range': (0.001, 10),
    'elasticnet_l1_ratio': 0.5,
    
    # Validação
    'cv_folds': 5,
    'test_size': 0.2,
    'random_state': 42,
    
    # Intervalos de Confiança
    'nivel_confianca': 0.95,
    'bootstrap_n': 1000
}

# =============================================================================
# LIMIARES DE RISCO CLIMÁTICO
# =============================================================================

LIMIARES_RISCO = {
    'seca': {
        'moderada': (-1.0, -0.5),   # SPI
        'severa': (-1.5, -1.0),
        'extrema': (-2.0, -1.5),
        'excepcional': (float('-inf'), -2.0)
    },
    'inundacao': {
        'alerta': 50,      # mm/24h
        'perigo': 80,
        'emergencia': 120
    },
    'geada': {
        'fraca': (0, 3),       # °C min
        'moderada': (-3, 0),
        'forte': (-6, -3),
        'severa': (float('-inf'), -6)
    },
    'granizo': {
        'pequeno': (0.5, 1.5),   # diâmetro cm
        'medio': (1.5, 3.0),
        'grande': (3.0, 5.0),
        'gigante': (5.0, float('inf'))
    }
}

# =============================================================================
# CENÁRIOS CLIMÁTICOS (RCP - Representative Concentration Pathways)
# =============================================================================

CENARIOS_CLIMATICOS = {
    'RCP2.6': {
        'nome': 'Otimista (RCP 2.6)',
        'aumento_temp_2050': 1.0,  # °C
        'aumento_temp_2100': 1.5,
        'variacao_precip': 0.05    # +5%
    },
    'RCP4.5': {
        'nome': 'Intermediário (RCP 4.5)',
        'aumento_temp_2050': 1.5,
        'aumento_temp_2100': 2.5,
        'variacao_precip': 0.0
    },
    'RCP8.5': {
        'nome': 'Pessimista (RCP 8.5)',
        'aumento_temp_2050': 2.0,
        'aumento_temp_2100': 4.5,
        'variacao_precip': -0.10   # -10%
    }
}

# =============================================================================
# CONFIGURAÇÕES DE VISUALIZAÇÃO
# =============================================================================

CONFIGURACAO_GRAFICOS = {
    'dpi': 150,
    'figsize_padrao': (12, 8),
    'figsize_grande': (16, 10),
    'figsize_mapa': (14, 12),
    'estilo': 'seaborn-v0_8-whitegrid',
    'paleta_cores': 'viridis',
    'formato_exportacao': 'png',
    
    # Cores dos estados
    'cores_estados': {
        'RS': '#1E88E5',
        'SC': '#43A047',
        'PR': '#FDD835'
    },
    
    # Cores de risco
    'cores_risco': {
        'baixo': '#4CAF50',
        'moderado': '#FFEB3B',
        'alto': '#FF9800',
        'muito_alto': '#F44336',
        'extremo': '#9C27B0'
    }
}

# =============================================================================
# PRECISÃO NUMÉRICA
# =============================================================================

PRECISAO = {
    'casas_decimais': 5,
    'formato_cientifico': '.5e',
    'formato_percentual': '.2%',
    'formato_monetario': ',.2f'
}

# =============================================================================
# PERÍODO DE ANÁLISE
# =============================================================================

PERIODO_ANALISE = {
    'ano_inicio': 2000,
    'ano_fim': 2024,
    'frequencia': 'M',  # Mensal
    'horizonte_previsao': 24  # meses
}

# =============================================================================
# URLS DAS APIS
# =============================================================================

URLS_API = {
    'inmet': 'https://apitempo.inmet.gov.br',
    'ibge_sidra': 'https://apisidra.ibge.gov.br',
    'bcb': 'https://api.bcb.gov.br',
    'cepea': 'https://www.cepea.esalq.usp.br'
}
