# -*- coding: utf-8 -*-
"""
Módulo de Coleta de Dados de Temperatura
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import warnings


class ColetorTemperatura:
    """
    Coleta e gera dados de temperatura para os estados do Sul do Brasil.
    Utiliza dados sintéticos baseados em padrões climáticos reais.
    """
    
    # Parâmetros climáticos médios por estado (baseados em dados históricos)
    PARAMETROS_CLIMATICOS = {
        'RS': {
            'temp_media_anual': 18.5,
            'amplitude_sazonal': 8.0,
            'desvio_padrao': 2.5,
            'tendencia_aquecimento': 0.02  # °C por ano
        },
        'SC': {
            'temp_media_anual': 19.0,
            'amplitude_sazonal': 7.0,
            'desvio_padrao': 2.3,
            'tendencia_aquecimento': 0.018
        },
        'PR': {
            'temp_media_anual': 19.5,
            'amplitude_sazonal': 6.5,
            'desvio_padrao': 2.4,
            'tendencia_aquecimento': 0.019
        }
    }
    
    def __init__(self, ano_inicio: int = 2000, ano_fim: int = 2024):
        self.ano_inicio = ano_inicio
        self.ano_fim = ano_fim
        self.dados = {}
        np.random.seed(42)
    
    def gerar_serie_temperatura(self, estado: str) -> pd.DataFrame:
        """
        Gera série temporal de temperatura mensal para um estado.
        """
        params = self.PARAMETROS_CLIMATICOS[estado]
        
        # Criar índice temporal mensal
        datas = pd.date_range(
            start=f'{self.ano_inicio}-01-01',
            end=f'{self.ano_fim}-12-31',
            freq='M'
        )
        n = len(datas)
        
        # Componente de tendência (aquecimento global)
        anos = (datas.year - self.ano_inicio)
        tendencia = params['tendencia_aquecimento'] * anos
        
        # Componente sazonal (padrão senoidal)
        meses = datas.month
        sazonalidade = -params['amplitude_sazonal'] * np.cos(2 * np.pi * meses / 12)
        
        # Componente aleatória (variabilidade)
        ruido = np.random.normal(0, params['desvio_padrao'], n)
        
        # Autocorrelação AR(1)
        phi = 0.6
        ar_component = np.zeros(n)
        ar_component[0] = ruido[0]
        for t in range(1, n):
            ar_component[t] = phi * ar_component[t-1] + ruido[t]
        
        # Temperatura final
        temperatura_media = params['temp_media_anual'] + tendencia + sazonalidade + ar_component
        
        # Temperatura máxima e mínima
        amplitude_diaria = 10 + 2 * np.random.randn(n)
        temperatura_maxima = temperatura_media + amplitude_diaria / 2
        temperatura_minima = temperatura_media - amplitude_diaria / 2
        
        df = pd.DataFrame({
            'data': datas,
            'estado': estado,
            'temperatura_media': np.round(temperatura_media, 2),
            'temperatura_maxima': np.round(temperatura_maxima, 2),
            'temperatura_minima': np.round(temperatura_minima, 2),
            'amplitude_termica': np.round(amplitude_diaria, 2)
        })
        
        df.set_index('data', inplace=True)
        return df
    
    def coletar_todos_estados(self) -> Dict[str, pd.DataFrame]:
        """Coleta dados de temperatura para todos os estados."""
        for estado in ['RS', 'SC', 'PR']:
            self.dados[estado] = self.gerar_serie_temperatura(estado)
        return self.dados
    
    def obter_dados_consolidados(self) -> pd.DataFrame:
        """Retorna DataFrame consolidado com todos os estados."""
        if not self.dados:
            self.coletar_todos_estados()
        
        dfs = []
        for estado, df in self.dados.items():
            df_temp = df.copy()
            df_temp['estado'] = estado
            dfs.append(df_temp)
        
        return pd.concat(dfs, axis=0)
    
    def calcular_anomalias(self) -> pd.DataFrame:
        """Calcula anomalias de temperatura em relação à média histórica."""
        if not self.dados:
            self.coletar_todos_estados()
        
        anomalias = []
        for estado, df in self.dados.items():
            media_historica = df['temperatura_media'].mean()
            df_anomalia = df.copy()
            df_anomalia['anomalia'] = df['temperatura_media'] - media_historica
            df_anomalia['estado'] = estado
            anomalias.append(df_anomalia)
        
        return pd.concat(anomalias, axis=0)
    
    def identificar_extremos(self, percentil_superior: float = 95,
                             percentil_inferior: float = 5) -> Dict[str, pd.DataFrame]:
        """Identifica eventos extremos de temperatura."""
        if not self.dados:
            self.coletar_todos_estados()
        
        extremos = {}
        for estado, df in self.dados.items():
            limite_superior = np.percentile(df['temperatura_media'], percentil_superior)
            limite_inferior = np.percentile(df['temperatura_media'], percentil_inferior)
            
            df_extremos = df[
                (df['temperatura_media'] > limite_superior) |
                (df['temperatura_media'] < limite_inferior)
            ].copy()
            df_extremos['tipo_extremo'] = np.where(
                df_extremos['temperatura_media'] > limite_superior,
                'onda_calor', 'frio_intenso'
            )
            extremos[estado] = df_extremos
        
        return extremos
    
    def resumo_estatistico(self) -> pd.DataFrame:
        """Retorna resumo estatístico por estado."""
        if not self.dados:
            self.coletar_todos_estados()
        
        resumo = []
        for estado, df in self.dados.items():
            resumo.append({
                'estado': estado,
                'n_observacoes': len(df),
                'temp_media': df['temperatura_media'].mean(),
                'temp_desvio': df['temperatura_media'].std(),
                'temp_min': df['temperatura_minima'].min(),
                'temp_max': df['temperatura_maxima'].max(),
                'amplitude_media': df['amplitude_termica'].mean()
            })
        
        return pd.DataFrame(resumo)
