# -*- coding: utf-8 -*-
"""
Módulo WLS - Mínimos Quadrados Ponderados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')


class ModeloWLS:
    """Regressão WLS para correção de heterocedasticidade."""
    
    def __init__(self):
        self.modelo = None
        self.resultado = None
        self.pesos = None
    
    def estimar_pesos(self, X: pd.DataFrame, y: pd.Series, metodo: str = 'residuos') -> np.ndarray:
        """Estima pesos para WLS."""
        X_const = sm.add_constant(X)
        ols = sm.OLS(y, X_const).fit()
        residuos = ols.resid
        
        if metodo == 'residuos':
            # Peso inversamente proporcional ao quadrado dos resíduos
            pesos = 1 / (residuos**2 + 1e-10)
        elif metodo == 'absoluto':
            # Peso inversamente proporcional ao valor absoluto
            pesos = 1 / (np.abs(residuos) + 1e-10)
        elif metodo == 'regressao':
            # Regride |resíduos| em X para estimar variância
            log_res2 = np.log(residuos**2 + 1e-10)
            aux = sm.OLS(log_res2, X_const).fit()
            pesos = 1 / np.exp(aux.fittedvalues)
        else:
            pesos = np.ones(len(y))
        
        return pesos / np.sum(pesos) * len(y)
    
    def ajustar(self, X: pd.DataFrame, y: pd.Series, pesos: np.ndarray = None) -> Dict:
        """Ajusta modelo WLS."""
        X_const = sm.add_constant(X)
        
        if pesos is None:
            pesos = self.estimar_pesos(X, y)
        
        self.pesos = pesos
        self.modelo = sm.WLS(y, X_const, weights=pesos)
        self.resultado = self.modelo.fit()
        
        return {
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.bse.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'r_quadrado': round(self.resultado.rsquared, 5),
            'r_quadrado_ajustado': round(self.resultado.rsquared_adj, 5)
        }
    
    def ajustar_fgls(self, X: pd.DataFrame, y: pd.Series, max_iter: int = 10) -> Dict:
        """Ajusta FGLS (Feasible GLS) iterativo."""
        X_const = sm.add_constant(X)
        
        # Passo 1: OLS inicial
        ols = sm.OLS(y, X_const).fit()
        residuos = ols.resid
        
        for _ in range(max_iter):
            # Passo 2: Estimar variância
            log_res2 = np.log(residuos**2 + 1e-10)
            aux = sm.OLS(log_res2, X_const).fit()
            var_estimada = np.exp(aux.fittedvalues)
            pesos = 1 / var_estimada
            
            # Passo 3: WLS
            wls = sm.WLS(y, X_const, weights=pesos).fit()
            residuos = wls.resid
        
        self.resultado = wls
        self.pesos = pesos
        
        return {
            'coeficientes': {k: round(v, 5) for k, v in wls.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in wls.bse.items()},
            'r_quadrado': round(wls.rsquared, 5)
        }
    
    def teste_white(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Teste de White para heterocedasticidade."""
        from statsmodels.stats.diagnostic import het_white
        
        X_const = sm.add_constant(X)
        ols = sm.OLS(y, X_const).fit()
        
        white_stat, white_p, f_stat, f_p = het_white(ols.resid, X_const)
        
        return {
            'lm_estatistica': round(white_stat, 5),
            'lm_p_valor': round(white_p, 5),
            'f_estatistica': round(f_stat, 5),
            'f_p_valor': round(f_p, 5),
            'heterocedasticidade': white_p < 0.05
        }
    
    def comparar_ols_wls(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compara OLS e WLS."""
        X_const = sm.add_constant(X)
        
        ols = sm.OLS(y, X_const).fit()
        wls_result = self.ajustar(X, y)
        
        return {
            'ols_coef': {k: round(v, 5) for k, v in ols.params.items()},
            'wls_coef': wls_result['coeficientes'],
            'ols_r2': round(ols.rsquared, 5),
            'wls_r2': wls_result['r_quadrado']
        }
