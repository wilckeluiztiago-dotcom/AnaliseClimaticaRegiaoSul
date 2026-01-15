# -*- coding: utf-8 -*-
"""
Módulo Regressão Robusta
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import statsmodels.api as sm
from statsmodels.robust.robust_linear_model import RLM
import warnings
warnings.filterwarnings('ignore')


class RegressaoRobusta:
    """Regressão robusta resistente a outliers."""
    
    def __init__(self):
        self.modelo = None
        self.resultado = None
    
    def ajustar_huber(self, X: pd.DataFrame, y: pd.Series, c: float = 1.345) -> Dict:
        """Ajusta usando M-estimador de Huber."""
        X_const = sm.add_constant(X)
        
        self.modelo = RLM(y, X_const, M=sm.robust.norms.HuberT(t=c))
        self.resultado = self.modelo.fit()
        
        return {
            'metodo': 'Huber',
            'constante_tuning': c,
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.bse.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'pesos': self.resultado.weights.round(4).tolist()
        }
    
    def ajustar_bisquare(self, X: pd.DataFrame, y: pd.Series, c: float = 4.685) -> Dict:
        """Ajusta usando M-estimador Bisquare (Tukey)."""
        X_const = sm.add_constant(X)
        
        self.modelo = RLM(y, X_const, M=sm.robust.norms.TukeyBiweight(c=c))
        self.resultado = self.modelo.fit()
        
        return {
            'metodo': 'Bisquare',
            'constante_tuning': c,
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.bse.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()}
        }
    
    def ajustar_mm(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Ajusta usando MM-estimador (alta breakdown + eficiência)."""
        # MM-estimation via iteração
        X_const = sm.add_constant(X)
        
        # Passo 1: Estimativa inicial robusta
        rlm_init = RLM(y, X_const, M=sm.robust.norms.TukeyBiweight()).fit()
        
        # Passo 2: Refinamento
        residuos = rlm_init.resid
        scale = 1.4826 * np.median(np.abs(residuos - np.median(residuos)))
        
        pesos = self._pesos_bisquare(residuos / scale)
        
        # WLS com pesos robustos
        wls = sm.WLS(y, X_const, weights=pesos).fit()
        
        return {
            'metodo': 'MM-estimator',
            'coeficientes': {k: round(v, 5) for k, v in wls.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in wls.bse.items()},
            'escala_robusta': round(scale, 5)
        }
    
    def _pesos_bisquare(self, u: np.ndarray, c: float = 4.685) -> np.ndarray:
        """Calcula pesos Bisquare."""
        pesos = np.where(np.abs(u) < c, (1 - (u/c)**2)**2, 0)
        return pesos
    
    def detectar_outliers(self, X: pd.DataFrame, y: pd.Series, 
                         limiar: float = 0.5) -> Dict:
        """Detecta outliers usando pesos da regressão robusta."""
        resultado = self.ajustar_huber(X, y)
        pesos = np.array(resultado['pesos'])
        
        outliers = np.where(pesos < limiar)[0]
        
        return {
            'n_outliers': len(outliers),
            'indices_outliers': outliers.tolist(),
            'pesos_outliers': pesos[outliers].tolist()
        }
    
    def comparar_ols_robusta(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compara OLS com regressão robusta."""
        X_const = sm.add_constant(X)
        ols = sm.OLS(y, X_const).fit()
        robusta = self.ajustar_huber(X, y)
        
        diferenca = {
            k: round(abs(ols.params[k] - robusta['coeficientes'][k]), 5)
            for k in ols.params.keys()
        }
        
        return {
            'ols': {k: round(v, 5) for k, v in ols.params.items()},
            'robusta': robusta['coeficientes'],
            'diferenca_absoluta': diferenca,
            'outliers_detectados': self.detectar_outliers(X, y)['n_outliers']
        }
    
    def prever(self, X_novo: pd.DataFrame) -> np.ndarray:
        """Gera previsões."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        X_const = sm.add_constant(X_novo)
        return self.resultado.predict(X_const).round(5)
