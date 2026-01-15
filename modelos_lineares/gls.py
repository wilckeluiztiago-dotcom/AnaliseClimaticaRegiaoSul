# -*- coding: utf-8 -*-
"""
Módulo GLS - Mínimos Quadrados Generalizados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')


class ModeloGLS:
    """Regressão GLS para correção de autocorrelação."""
    
    def __init__(self):
        self.modelo = None
        self.resultado = None
        self.rho = None
    
    def ajustar_cochrane_orcutt(self, X: pd.DataFrame, y: pd.Series, 
                                max_iter: int = 100, tol: float = 1e-6) -> Dict:
        """Ajusta usando procedimento iterativo de Cochrane-Orcutt."""
        X_const = sm.add_constant(X)
        
        # Estimativa OLS inicial
        ols = sm.OLS(y, X_const).fit()
        residuos = ols.resid
        
        # Iteração
        rho_anterior = 0
        for i in range(max_iter):
            # Estimar rho
            rho = np.corrcoef(residuos[:-1], residuos[1:])[0, 1]
            
            if abs(rho - rho_anterior) < tol:
                break
            
            # Transformar variáveis
            y_trans = y.iloc[1:].values - rho * y.iloc[:-1].values
            X_trans = X_const.iloc[1:].values - rho * X_const.iloc[:-1].values
            
            # Reestimar
            ols = sm.OLS(y_trans, X_trans).fit()
            residuos = ols.resid
            rho_anterior = rho
        
        self.resultado = ols
        self.rho = rho
        
        return {
            'coeficientes': {f'x{i}': round(v, 5) for i, v in enumerate(ols.params)},
            'rho_estimado': round(rho, 5),
            'iteracoes': i + 1,
            'r_quadrado': round(ols.rsquared, 5),
            'durbin_watson': round(sm.stats.stattools.durbin_watson(ols.resid), 5)
        }
    
    def ajustar_prais_winsten(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Ajusta usando transformação de Prais-Winsten."""
        X_const = sm.add_constant(X)
        
        # OLS inicial para estimar rho
        ols = sm.OLS(y, X_const).fit()
        rho = np.corrcoef(ols.resid[:-1], ols.resid[1:])[0, 1]
        
        # Transformação Prais-Winsten (preserva primeira observação)
        n = len(y)
        y_trans = np.zeros(n)
        X_trans = np.zeros((n, X_const.shape[1]))
        
        # Primeira observação
        y_trans[0] = y.iloc[0] * np.sqrt(1 - rho**2)
        X_trans[0] = X_const.iloc[0].values * np.sqrt(1 - rho**2)
        
        # Demais observações
        for t in range(1, n):
            y_trans[t] = y.iloc[t] - rho * y.iloc[t-1]
            X_trans[t] = X_const.iloc[t].values - rho * X_const.iloc[t-1].values
        
        self.modelo = sm.OLS(y_trans, X_trans)
        self.resultado = self.modelo.fit()
        self.rho = rho
        
        return {
            'coeficientes': {f'x{i}': round(v, 5) for i, v in enumerate(self.resultado.params)},
            'erros_padrao': {f'x{i}': round(v, 5) for i, v in enumerate(self.resultado.bse)},
            'rho_estimado': round(rho, 5),
            'r_quadrado': round(self.resultado.rsquared, 5),
            'durbin_watson': round(sm.stats.stattools.durbin_watson(self.resultado.resid), 5)
        }
    
    def ajustar_gls(self, X: pd.DataFrame, y: pd.Series, 
                    sigma: np.ndarray = None) -> Dict:
        """Ajusta GLS com matriz de covariância fornecida."""
        X_const = sm.add_constant(X)
        
        if sigma is None:
            # Usar OLS para estimar sigma
            ols = sm.OLS(y, X_const).fit()
            sigma = np.eye(len(y))
        
        self.modelo = sm.GLS(y, X_const, sigma=sigma)
        self.resultado = self.modelo.fit()
        
        return {
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.bse.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'r_quadrado': round(self.resultado.rsquared, 5)
        }
    
    def comparar_ols_gls(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compara resultados OLS e GLS."""
        X_const = sm.add_constant(X)
        
        # OLS
        ols = sm.OLS(y, X_const).fit()
        
        # GLS (Cochrane-Orcutt)
        gls = self.ajustar_cochrane_orcutt(X, y)
        
        return {
            'ols': {
                'coeficientes': {k: round(v, 5) for k, v in ols.params.items()},
                'durbin_watson': round(sm.stats.stattools.durbin_watson(ols.resid), 5)
            },
            'gls': gls,
            'melhoria_dw': round(gls['durbin_watson'] - sm.stats.stattools.durbin_watson(ols.resid), 5)
        }
