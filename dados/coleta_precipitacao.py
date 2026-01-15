# -*- coding: utf-8 -*-
"""
Módulo de Coleta de Dados de Precipitação
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from scipy import stats


class ColetorPrecipitacao:
    """
    Coleta e gera dados de precipitação para os estados do Sul do Brasil.
    """
    
    # Parâmetros de precipitação por estado (mm/mês)
    PARAMETROS = {
        'RS': {
            'precip_media_anual': 1500,
            'sazonalidade': [140, 130, 120, 115, 125, 140, 155, 135, 150, 160, 135, 145],
            'desvio_padrao': 40,
            'prob_chuva': 0.45
        },
        'SC': {
            'precip_media_anual': 1600,
            'sazonalidade': [165, 175, 155, 115, 105, 95, 105, 100, 130, 150, 135, 170],
            'desvio_padrao': 45,
            'prob_chuva': 0.48
        },
        'PR': {
            'precip_media_anual': 1550,
            'sazonalidade': [175, 170, 145, 95, 105, 90, 85, 80, 110, 145, 140, 170],
            'desvio_padrao': 42,
            'prob_chuva': 0.46
        }
    }
    
    def __init__(self, ano_inicio: int = 2000, ano_fim: int = 2024):
        self.ano_inicio = ano_inicio
        self.ano_fim = ano_fim
        self.dados = {}
        np.random.seed(43)
    
    def gerar_serie_precipitacao(self, estado: str) -> pd.DataFrame:
        """Gera série temporal de precipitação mensal."""
        params = self.PARAMETROS[estado]
        
        datas = pd.date_range(
            start=f'{self.ano_inicio}-01-01',
            end=f'{self.ano_fim}-12-31',
            freq='M'
        )
        n = len(datas)
        
        # Base sazonal
        meses = datas.month - 1
        base_sazonal = np.array([params['sazonalidade'][m] for m in meses])
        
        # Variabilidade interanual (usa distribuição Gamma para precipitação)
        shape = (base_sazonal / params['desvio_padrao']) ** 2
        scale = params['desvio_padrao'] ** 2 / base_sazonal
        precipitacao = np.zeros(n)
        
        for i in range(n):
            precipitacao[i] = np.random.gamma(shape[i], scale[i])
        
        # Dias com chuva
        dias_chuva = np.random.binomial(30, params['prob_chuva'], n)
        
        # Intensidade média
        intensidade = np.where(dias_chuva > 0, precipitacao / dias_chuva, 0)
        
        df = pd.DataFrame({
            'data': datas,
            'estado': estado,
            'precipitacao_total': np.round(precipitacao, 2),
            'dias_chuva': dias_chuva,
            'intensidade_media': np.round(intensidade, 2),
            'precip_maxima_diaria': np.round(intensidade * (1 + np.random.exponential(0.5, n)), 2)
        })
        
        df.set_index('data', inplace=True)
        return df
    
    def coletar_todos_estados(self) -> Dict[str, pd.DataFrame]:
        """Coleta dados de precipitação para todos os estados."""
        for estado in ['RS', 'SC', 'PR']:
            self.dados[estado] = self.gerar_serie_precipitacao(estado)
        return self.dados
    
    def calcular_spi(self, escala: int = 3) -> Dict[str, pd.DataFrame]:
        """
        Calcula o Standardized Precipitation Index (SPI).
        """
        if not self.dados:
            self.coletar_todos_estados()
        
        spi_dados = {}
        for estado, df in self.dados.items():
            precip = df['precipitacao_total'].values
            precip_acum = pd.Series(precip).rolling(window=escala).sum().values
            
            # Ajuste distribuição Gamma e cálculo do SPI
            valid = ~np.isnan(precip_acum) & (precip_acum > 0)
            spi = np.full(len(precip_acum), np.nan)
            
            if np.sum(valid) > 10:
                params = stats.gamma.fit(precip_acum[valid], floc=0)
                cdf = stats.gamma.cdf(precip_acum, *params)
                spi = stats.norm.ppf(cdf)
                spi = np.clip(spi, -3, 3)
            
            df_spi = df.copy()
            df_spi[f'spi_{escala}'] = np.round(spi, 3)
            spi_dados[estado] = df_spi
        
        return spi_dados
    
    def identificar_secas(self, limiar_spi: float = -1.0) -> Dict[str, pd.DataFrame]:
        """Identifica períodos de seca usando SPI."""
        spi_dados = self.calcular_spi()
        
        secas = {}
        for estado, df in spi_dados.items():
            df_seca = df[df['spi_3'] < limiar_spi].copy()
            df_seca['severidade'] = pd.cut(
                df_seca['spi_3'],
                bins=[-np.inf, -2.0, -1.5, -1.0],
                labels=['extrema', 'severa', 'moderada']
            )
            secas[estado] = df_seca
        
        return secas
    
    def resumo_estatistico(self) -> pd.DataFrame:
        """Resumo estatístico por estado."""
        if not self.dados:
            self.coletar_todos_estados()
        
        resumo = []
        for estado, df in self.dados.items():
            resumo.append({
                'estado': estado,
                'precip_media_mensal': df['precipitacao_total'].mean(),
                'precip_anual': df['precipitacao_total'].sum() / (self.ano_fim - self.ano_inicio + 1),
                'precip_max_mensal': df['precipitacao_total'].max(),
                'precip_min_mensal': df['precipitacao_total'].min(),
                'dias_chuva_media': df['dias_chuva'].mean()
            })
        
        return pd.DataFrame(resumo)
