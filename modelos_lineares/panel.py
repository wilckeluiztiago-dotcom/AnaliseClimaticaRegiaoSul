# -*- coding: utf-8 -*-
"""
Módulo de Dados em Painel
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
from linearmodels.panel import PanelOLS, PooledOLS, RandomEffects, BetweenOLS
import warnings
warnings.filterwarnings('ignore')


class ModeloPainel:
    """Modelos de dados em painel para análise regional."""
    
    def __init__(self):
        self.modelo = None
        self.resultado = None
    
    def preparar_painel(self, df: pd.DataFrame, 
                        entidade: str = 'estado',
                        tempo: str = 'ano') -> pd.DataFrame:
        """Prepara dados para análise em painel."""
        df_panel = df.copy()
        df_panel = df_panel.set_index([entidade, tempo])
        return df_panel
    
    def ajustar_pooled(self, y: pd.Series, X: pd.DataFrame) -> Dict:
        """Ajusta modelo pooled (ignora estrutura de painel)."""
        self.modelo = PooledOLS(y, X)
        self.resultado = self.modelo.fit()
        
        return {
            'metodo': 'Pooled OLS',
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.std_errors.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'r_quadrado': round(self.resultado.rsquared, 5)
        }
    
    def ajustar_efeitos_fixos(self, y: pd.Series, X: pd.DataFrame,
                              efeitos: str = 'entity') -> Dict:
        """
        Ajusta modelo de efeitos fixos.
        efeitos: 'entity', 'time', 'both'
        """
        entity_effects = efeitos in ['entity', 'both']
        time_effects = efeitos in ['time', 'both']
        
        self.modelo = PanelOLS(y, X, entity_effects=entity_effects, 
                               time_effects=time_effects)
        self.resultado = self.modelo.fit()
        
        return {
            'metodo': f'Efeitos Fixos ({efeitos})',
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.std_errors.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'r_quadrado_within': round(self.resultado.rsquared_within, 5),
            'r_quadrado_between': round(self.resultado.rsquared_between, 5) if hasattr(self.resultado, 'rsquared_between') else None,
            'f_estatistica': round(self.resultado.f_statistic.stat, 5),
            'f_p_valor': round(self.resultado.f_statistic.pval, 5)
        }
    
    def ajustar_efeitos_aleatorios(self, y: pd.Series, X: pd.DataFrame) -> Dict:
        """Ajusta modelo de efeitos aleatórios."""
        self.modelo = RandomEffects(y, X)
        self.resultado = self.modelo.fit()
        
        return {
            'metodo': 'Efeitos Aleatórios',
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.std_errors.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'r_quadrado': round(self.resultado.rsquared, 5)
        }
    
    def teste_hausman(self, y: pd.Series, X: pd.DataFrame) -> Dict:
        """Teste de Hausman para escolha entre FE e RE."""
        # Efeitos Fixos
        fe = PanelOLS(y, X, entity_effects=True).fit()
        
        # Efeitos Aleatórios
        re = RandomEffects(y, X).fit()
        
        # Diferença dos coeficientes
        b_fe = fe.params.values
        b_re = re.params.values
        
        # Variância da diferença
        v_fe = fe.cov.values
        v_re = re.cov.values
        
        diff = b_fe - b_re
        v_diff = v_fe - v_re
        
        try:
            chi2 = float(diff.T @ np.linalg.inv(v_diff) @ diff)
            df = len(diff)
            from scipy import stats
            p_valor = 1 - stats.chi2.cdf(chi2, df)
        except:
            chi2, p_valor = np.nan, np.nan
        
        return {
            'estatistica_chi2': round(chi2, 5) if not np.isnan(chi2) else None,
            'graus_liberdade': len(diff),
            'p_valor': round(p_valor, 5) if not np.isnan(p_valor) else None,
            'recomendacao': 'Efeitos Fixos' if p_valor < 0.05 else 'Efeitos Aleatórios'
        }
    
    def resumo_comparativo(self, y: pd.Series, X: pd.DataFrame) -> Dict:
        """Compara todos os modelos de painel."""
        return {
            'pooled': self.ajustar_pooled(y, X),
            'efeitos_fixos': self.ajustar_efeitos_fixos(y, X),
            'efeitos_aleatorios': self.ajustar_efeitos_aleatorios(y, X),
            'teste_hausman': self.teste_hausman(y, X)
        }
