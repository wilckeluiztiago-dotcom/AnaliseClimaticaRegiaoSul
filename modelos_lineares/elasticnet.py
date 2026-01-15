# -*- coding: utf-8 -*-
"""
Módulo Elastic Net - Combinação de L1 e L2
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class ModeloElasticNet:
    """Regressão Elastic Net combinando LASSO e Ridge."""
    
    def __init__(self):
        self.modelo = None
        self.scaler = StandardScaler()
    
    def ajustar(self, X: pd.DataFrame, y: pd.Series, 
                alpha: float = 1.0, l1_ratio: float = 0.5) -> Dict:
        """Ajusta Elastic Net."""
        X_scaled = self.scaler.fit_transform(X)
        
        self.modelo = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, max_iter=10000)
        self.modelo.fit(X_scaled, y)
        
        y_pred = self.modelo.predict(X_scaled)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        
        return {
            'alpha': alpha,
            'l1_ratio': l1_ratio,
            'intercepto': round(self.modelo.intercept_, 5),
            'coeficientes': {col: round(c, 5) for col, c in zip(X.columns, self.modelo.coef_)},
            'r_quadrado': round(r2, 5),
            'n_variaveis_nao_zero': sum(abs(c) > 1e-10 for c in self.modelo.coef_)
        }
    
    def ajustar_cv(self, X: pd.DataFrame, y: pd.Series, 
                   l1_ratio: list = None, cv: int = 5) -> Dict:
        """Ajusta com validação cruzada para alpha e l1_ratio."""
        X_scaled = self.scaler.fit_transform(X)
        
        if l1_ratio is None:
            l1_ratio = [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        
        self.modelo = ElasticNetCV(l1_ratio=l1_ratio, cv=cv, max_iter=10000)
        self.modelo.fit(X_scaled, y)
        
        y_pred = self.modelo.predict(X_scaled)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        
        return {
            'alpha_otimo': round(self.modelo.alpha_, 6),
            'l1_ratio_otimo': round(self.modelo.l1_ratio_, 4),
            'intercepto': round(self.modelo.intercept_, 5),
            'coeficientes': {col: round(c, 5) for col, c in zip(X.columns, self.modelo.coef_)},
            'r_quadrado': round(r2, 5)
        }
    
    def comparar_regularizacoes(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compara LASSO, Ridge e Elastic Net."""
        from .ridge import ModeloRidge
        from .lasso import ModeloLASSO
        
        ridge = ModeloRidge()
        lasso = ModeloLASSO()
        
        r_ridge = ridge.ajustar_cv(X, y)
        r_lasso = lasso.ajustar_cv(X, y)
        r_elastic = self.ajustar_cv(X, y)
        
        return {
            'ridge': {'r2': r_ridge['r_quadrado'], 'alpha': r_ridge['alpha_otimo']},
            'lasso': {'r2': r_lasso['r_quadrado'], 'alpha': r_lasso['alpha_otimo'], 
                     'n_vars': r_lasso['n_variaveis']},
            'elastic_net': {'r2': r_elastic['r_quadrado'], 'alpha': r_elastic['alpha_otimo'],
                           'l1_ratio': r_elastic['l1_ratio_otimo']}
        }
    
    def prever(self, X_novo: pd.DataFrame) -> np.ndarray:
        """Gera previsões."""
        if self.modelo is None:
            raise ValueError("Modelo não ajustado.")
        
        X_scaled = self.scaler.transform(X_novo)
        return self.modelo.predict(X_scaled).round(5)
