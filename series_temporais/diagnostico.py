# -*- coding: utf-8 -*-
"""
Módulo de Diagnóstico Residual
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
import warnings
warnings.filterwarnings('ignore')


class DiagnosticoResidual:
    """Diagnósticos de resíduos para modelos de séries temporais."""
    
    def __init__(self):
        self.resultados = {}
    
    def teste_normalidade(self, residuos: np.ndarray) -> Dict:
        """Testes de normalidade dos resíduos."""
        residuos_limpos = residuos[~np.isnan(residuos)]
        
        # Shapiro-Wilk (para n < 5000)
        if len(residuos_limpos) <= 5000:
            sw_stat, sw_p = stats.shapiro(residuos_limpos)
        else:
            sw_stat, sw_p = stats.shapiro(np.random.choice(residuos_limpos, 5000, replace=False))
        
        # Jarque-Bera
        jb_stat, jb_p = stats.jarque_bera(residuos_limpos)
        
        # D'Agostino-Pearson
        dp_stat, dp_p = stats.normaltest(residuos_limpos)
        
        return {
            'shapiro_wilk': {'estatistica': round(sw_stat, 5), 'p_valor': round(sw_p, 5)},
            'jarque_bera': {'estatistica': round(jb_stat, 5), 'p_valor': round(jb_p, 5)},
            'dagostino': {'estatistica': round(dp_stat, 5), 'p_valor': round(dp_p, 5)},
            'normal': sw_p > 0.05 and jb_p > 0.05,
            'assimetria': round(stats.skew(residuos_limpos), 5),
            'curtose': round(stats.kurtosis(residuos_limpos), 5)
        }
    
    def teste_homocedasticidade(self, residuos: np.ndarray, 
                                 exog: np.ndarray = None) -> Dict:
        """Teste de homocedasticidade (variância constante)."""
        residuos_limpos = residuos[~np.isnan(residuos)]
        n = len(residuos_limpos)
        
        if exog is None:
            exog = np.column_stack([np.ones(n), np.arange(n)])
        
        try:
            bp_stat, bp_p, _, _ = het_breuschpagan(residuos_limpos, exog)
        except:
            bp_stat, bp_p = np.nan, np.nan
        
        # Teste de Goldfeld-Quandt simplificado
        meio = n // 2
        var1 = np.var(residuos_limpos[:meio])
        var2 = np.var(residuos_limpos[meio:])
        f_stat = var2 / var1 if var1 > 0 else np.inf
        
        return {
            'breusch_pagan': {'estatistica': round(bp_stat, 5) if not np.isnan(bp_stat) else None, 
                             'p_valor': round(bp_p, 5) if not np.isnan(bp_p) else None},
            'razao_variancias': round(f_stat, 5),
            'homocedastico': bp_p > 0.05 if not np.isnan(bp_p) else None
        }
    
    def teste_autocorrelacao(self, residuos: np.ndarray, lags: int = 20) -> Dict:
        """Teste de autocorrelação dos resíduos."""
        residuos_limpos = residuos[~np.isnan(residuos)]
        
        # Durbin-Watson
        diff = np.diff(residuos_limpos)
        dw = np.sum(diff**2) / np.sum(residuos_limpos**2)
        
        # Ljung-Box
        lb_result = acorr_ljungbox(residuos_limpos, lags=[10, 20], return_df=True)
        
        return {
            'durbin_watson': round(dw, 5),
            'dw_interpretacao': 'Autocorrelação positiva' if dw < 1.5 else 
                               ('Autocorrelação negativa' if dw > 2.5 else 'Sem autocorrelação'),
            'ljung_box_10': {'estatistica': round(lb_result['lb_stat'].iloc[0], 5),
                           'p_valor': round(lb_result['lb_pvalue'].iloc[0], 5)},
            'ljung_box_20': {'estatistica': round(lb_result['lb_stat'].iloc[1], 5),
                           'p_valor': round(lb_result['lb_pvalue'].iloc[1], 5)},
            'sem_autocorrelacao': lb_result['lb_pvalue'].iloc[1] > 0.05
        }
    
    def estatisticas_residuos(self, residuos: np.ndarray) -> Dict:
        """Estatísticas descritivas dos resíduos."""
        residuos_limpos = residuos[~np.isnan(residuos)]
        
        return {
            'n': len(residuos_limpos),
            'media': round(np.mean(residuos_limpos), 8),
            'mediana': round(np.median(residuos_limpos), 5),
            'desvio_padrao': round(np.std(residuos_limpos), 5),
            'variancia': round(np.var(residuos_limpos), 5),
            'minimo': round(np.min(residuos_limpos), 5),
            'maximo': round(np.max(residuos_limpos), 5),
            'amplitude': round(np.max(residuos_limpos) - np.min(residuos_limpos), 5)
        }
    
    def diagnostico_completo(self, residuos: np.ndarray) -> Dict:
        """Executa todos os diagnósticos."""
        self.resultados = {
            'estatisticas': self.estatisticas_residuos(residuos),
            'normalidade': self.teste_normalidade(residuos),
            'homocedasticidade': self.teste_homocedasticidade(residuos),
            'autocorrelacao': self.teste_autocorrelacao(residuos)
        }
        
        # Avaliação geral
        problemas = []
        if not self.resultados['normalidade']['normal']:
            problemas.append('Resíduos não-normais')
        if self.resultados['homocedasticidade']['homocedastico'] == False:
            problemas.append('Heterocedasticidade detectada')
        if not self.resultados['autocorrelacao']['sem_autocorrelacao']:
            problemas.append('Autocorrelação presente')
        
        self.resultados['avaliacao'] = {
            'modelo_adequado': len(problemas) == 0,
            'problemas': problemas if problemas else ['Nenhum problema detectado']
        }
        
        return self.resultados
