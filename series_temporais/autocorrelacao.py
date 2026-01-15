# -*- coding: utf-8 -*-
"""
Módulo de Análise de Autocorrelação
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')


class AnaliseAutocorrelacao:
    """Análise de funções de autocorrelação ACF e PACF."""
    
    def __init__(self, nlags: int = 40):
        self.nlags = nlags
        self.acf_values = None
        self.pacf_values = None
    
    def calcular_acf(self, serie: pd.Series, alpha: float = 0.05) -> Dict:
        """Calcula função de autocorrelação (ACF)."""
        serie_limpa = serie.dropna()
        
        valores, confint = acf(serie_limpa, nlags=self.nlags, alpha=alpha)
        
        self.acf_values = valores
        
        # Lags significativos
        limite_sup = confint[:, 1] - valores
        significativos = [i for i in range(1, len(valores)) 
                        if abs(valores[i]) > limite_sup[i]]
        
        return {
            'valores': [round(v, 5) for v in valores],
            'intervalo_confianca': [[round(c[0], 5), round(c[1], 5)] for c in confint],
            'lags_significativos': significativos,
            'decaimento': 'exponencial' if len(significativos) > 5 else 'abrupto'
        }
    
    def calcular_pacf(self, serie: pd.Series, alpha: float = 0.05) -> Dict:
        """Calcula função de autocorrelação parcial (PACF)."""
        serie_limpa = serie.dropna()
        
        nlags_ajustado = min(self.nlags, len(serie_limpa) // 2 - 2)
        valores, confint = pacf(serie_limpa, nlags=nlags_ajustado, alpha=alpha)
        
        self.pacf_values = valores
        
        limite_sup = confint[:, 1] - valores
        significativos = [i for i in range(1, len(valores)) 
                        if abs(valores[i]) > limite_sup[i]]
        
        return {
            'valores': [round(v, 5) for v in valores],
            'intervalo_confianca': [[round(c[0], 5), round(c[1], 5)] for c in confint],
            'lags_significativos': significativos,
            'ordem_ar_sugerida': len(significativos)
        }
    
    def teste_ljung_box(self, serie: pd.Series, lags: List[int] = None) -> Dict:
        """Teste Ljung-Box para autocorrelação serial."""
        serie_limpa = serie.dropna()
        
        if lags is None:
            lags = [10, 20, 30]
        
        resultado = acorr_ljungbox(serie_limpa, lags=lags, return_df=True)
        
        return {
            'lags': lags,
            'estatisticas': [round(v, 5) for v in resultado['lb_stat'].values],
            'p_valores': [round(v, 5) for v in resultado['lb_pvalue'].values],
            'autocorrelacao_presente': any(resultado['lb_pvalue'] < 0.05)
        }
    
    def sugerir_ordem_arima(self, serie: pd.Series) -> Dict:
        """Sugere ordem (p, d, q) baseado em ACF/PACF."""
        acf_result = self.calcular_acf(serie)
        pacf_result = self.calcular_pacf(serie)
        
        p_sugerido = len(pacf_result['lags_significativos'])
        q_sugerido = len([l for l in acf_result['lags_significativos'] if l <= 5])
        
        # Verificar estacionariedade
        from statsmodels.tsa.stattools import adfuller
        adf = adfuller(serie.dropna())
        d_sugerido = 0 if adf[1] < 0.05 else 1
        
        return {
            'p_sugerido': min(p_sugerido, 5),
            'd_sugerido': d_sugerido,
            'q_sugerido': min(q_sugerido, 5),
            'ordem_sugerida': (min(p_sugerido, 5), d_sugerido, min(q_sugerido, 5)),
            'justificativa': f'PACF sugere AR({p_sugerido}), ACF sugere MA({q_sugerido})'
        }
    
    def correlacao_cruzada(self, serie1: pd.Series, serie2: pd.Series,
                          maxlags: int = 20) -> Dict:
        """Calcula correlação cruzada entre duas séries."""
        s1 = (serie1 - serie1.mean()) / serie1.std()
        s2 = (serie2 - serie2.mean()) / serie2.std()
        
        correlacoes = []
        for lag in range(-maxlags, maxlags + 1):
            if lag < 0:
                corr = s1[:lag].corr(s2[-lag:])
            elif lag > 0:
                corr = s1[lag:].corr(s2[:-lag])
            else:
                corr = s1.corr(s2)
            correlacoes.append(round(corr, 5) if not np.isnan(corr) else 0)
        
        lag_maximo = correlacoes.index(max(correlacoes)) - maxlags
        
        return {
            'lags': list(range(-maxlags, maxlags + 1)),
            'correlacoes': correlacoes,
            'lag_correlacao_maxima': lag_maximo,
            'correlacao_maxima': round(max(correlacoes), 5)
        }
