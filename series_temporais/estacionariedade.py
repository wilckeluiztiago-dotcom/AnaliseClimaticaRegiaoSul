# -*- coding: utf-8 -*-
"""
Módulo de Testes de Estacionariedade
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
from statsmodels.tsa.stattools import adfuller, kpss
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class TestesEstacionariedade:
    """Testes de estacionariedade para séries temporais."""
    
    def __init__(self):
        self.resultados = {}
    
    def adf(self, serie: pd.Series, maxlag: int = None, 
            regression: str = 'c') -> Dict:
        """
        Teste Augmented Dickey-Fuller.
        H0: Série tem raiz unitária (não estacionária)
        regression: 'c' (constante), 'ct' (constante+tendência), 'n' (nenhum)
        """
        serie_limpa = serie.dropna()
        resultado = adfuller(serie_limpa, maxlag=maxlag, regression=regression)
        
        teste_adf = {
            'estatistica': round(resultado[0], 5),
            'p_valor': round(resultado[1], 5),
            'lags_usados': resultado[2],
            'n_obs': resultado[3],
            'valores_criticos': {k: round(v, 5) for k, v in resultado[4].items()},
            'estacionaria': resultado[1] < 0.05,
            'hipotese': 'Rejeitamos H0 (estacionária)' if resultado[1] < 0.05 else 'Não rejeitamos H0 (raiz unitária)'
        }
        
        self.resultados['adf'] = teste_adf
        return teste_adf
    
    def kpss(self, serie: pd.Series, regression: str = 'c', 
             nlags: str = 'auto') -> Dict:
        """
        Teste KPSS.
        H0: Série é estacionária
        regression: 'c' (level), 'ct' (tendência)
        """
        serie_limpa = serie.dropna()
        stat, p_valor, lags, crit = kpss(serie_limpa, regression=regression, nlags=nlags)
        
        teste_kpss = {
            'estatistica': round(stat, 5),
            'p_valor': round(p_valor, 5),
            'lags_usados': lags,
            'valores_criticos': {k: round(v, 5) for k, v in crit.items()},
            'estacionaria': p_valor > 0.05,
            'hipotese': 'Não rejeitamos H0 (estacionária)' if p_valor > 0.05 else 'Rejeitamos H0 (não estacionária)'
        }
        
        self.resultados['kpss'] = teste_kpss
        return teste_kpss
    
    def phillips_perron(self, serie: pd.Series) -> Dict:
        """Teste Phillips-Perron (aproximação)."""
        from statsmodels.tsa.stattools import adfuller
        
        serie_limpa = serie.dropna()
        # PP é similar ao ADF com correção não-paramétrica
        resultado = adfuller(serie_limpa, regression='c', autolag='AIC')
        
        return {
            'estatistica': round(resultado[0], 5),
            'p_valor': round(resultado[1], 5),
            'valores_criticos': {k: round(v, 5) for k, v in resultado[4].items()},
            'estacionaria': resultado[1] < 0.05
        }
    
    def teste_completo(self, serie: pd.Series) -> Dict:
        """Executa todos os testes e retorna diagnóstico consolidado."""
        adf = self.adf(serie)
        kpss_result = self.kpss(serie)
        
        # Diagnóstico combinado
        if adf['estacionaria'] and kpss_result['estacionaria']:
            diagnostico = 'ESTACIONÁRIA (confirmado por ADF e KPSS)'
        elif not adf['estacionaria'] and not kpss_result['estacionaria']:
            diagnostico = 'NÃO ESTACIONÁRIA (confirmado por ADF e KPSS)'
        elif adf['estacionaria'] and not kpss_result['estacionaria']:
            diagnostico = 'TENDÊNCIA ESTACIONÁRIA (diferença entre testes)'
        else:
            diagnostico = 'DIFERENÇA ESTACIONÁRIA (diferença entre testes)'
        
        return {
            'adf': adf,
            'kpss': kpss_result,
            'diagnostico': diagnostico,
            'recomendacao': 'Nenhuma diferenciação necessária' if adf['estacionaria'] else 'Diferenciar a série'
        }
    
    def ordem_integracao(self, serie: pd.Series, max_d: int = 2) -> int:
        """Determina ordem de integração da série."""
        d = 0
        serie_atual = serie.dropna()
        
        while d < max_d:
            adf = self.adf(serie_atual)
            if adf['estacionaria']:
                break
            d += 1
            serie_atual = serie_atual.diff().dropna()
        
        return d
    
    def teste_tendencia(self, serie: pd.Series) -> Dict:
        """Teste de presença de tendência linear."""
        serie_limpa = serie.dropna()
        n = len(serie_limpa)
        x = np.arange(n)
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, serie_limpa)
        
        return {
            'inclinacao': round(slope, 6),
            'intercepto': round(intercept, 5),
            'r_quadrado': round(r_value**2, 5),
            'p_valor': round(p_value, 5),
            'erro_padrao': round(std_err, 6),
            'tendencia_significativa': p_value < 0.05
        }
