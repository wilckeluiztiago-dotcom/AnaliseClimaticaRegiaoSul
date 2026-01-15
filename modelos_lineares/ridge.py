# -*- coding: utf-8 -*-
"""
Módulo Ridge - Regressão com Regularização L2
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class ModeloRidge:
    """Regressão Ridge com validação cruzada para seleção de lambda."""
    
    def __init__(self):
        self.modelo = None
        self.scaler = StandardScaler()
        self.alpha_otimo = None
        self.coeficientes_path = None
    
    def ajustar(self, X: pd.DataFrame, y: pd.Series, alpha: float = 1.0) -> Dict:
        """Ajusta Ridge com alpha fixo."""
        X_scaled = self.scaler.fit_transform(X)
        
        self.modelo = Ridge(alpha=alpha)
        self.modelo.fit(X_scaled, y)
        
        y_pred = self.modelo.predict(X_scaled)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res/ss_tot
        
        return {
            'alpha': alpha,
            'intercepto': round(self.modelo.intercept_, 5),
            'coeficientes': {col: round(c, 5) for col, c in zip(X.columns, self.modelo.coef_)},
            'r_quadrado': round(r2, 5),
            'norma_l2': round(np.sqrt(np.sum(self.modelo.coef_**2)), 5)
        }
    
    def ajustar_cv(self, X: pd.DataFrame, y: pd.Series, 
                   alphas: List[float] = None, cv: int = 5) -> Dict:
        """Ajusta Ridge com validação cruzada."""
        X_scaled = self.scaler.fit_transform(X)
        
        if alphas is None:
            alphas = np.logspace(-4, 4, 50)
        
        self.modelo = RidgeCV(alphas=alphas, cv=cv, scoring='neg_mean_squared_error')
        self.modelo.fit(X_scaled, y)
        
        self.alpha_otimo = self.modelo.alpha_
        
        y_pred = self.modelo.predict(X_scaled)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res/ss_tot
        
        return {
            'alpha_otimo': round(self.alpha_otimo, 6),
            'intercepto': round(self.modelo.intercept_, 5),
            'coeficientes': {col: round(c, 5) for col, c in zip(X.columns, self.modelo.coef_)},
            'r_quadrado': round(r2, 5)
        }
    
    def calcular_path(self, X: pd.DataFrame, y: pd.Series, 
                      alphas: List[float] = None) -> Dict:
        """Calcula trajetória dos coeficientes para diferentes alphas."""
        X_scaled = self.scaler.fit_transform(X)
        
        if alphas is None:
            alphas = np.logspace(-4, 4, 100)
        
        coefs = []
        for alpha in alphas:
            modelo = Ridge(alpha=alpha)
            modelo.fit(X_scaled, y)
            coefs.append(modelo.coef_)
        
        self.coeficientes_path = np.array(coefs)
        
        return {
            'alphas': [round(a, 6) for a in alphas],
            'coeficientes': {
                col: [round(c, 5) for c in self.coeficientes_path[:, i]]
                for i, col in enumerate(X.columns)
            }
        }
    
    def prever(self, X_novo: pd.DataFrame) -> np.ndarray:
        """Gera previsões."""
        if self.modelo is None:
            raise ValueError("Modelo não ajustado.")
        
        X_scaled = self.scaler.transform(X_novo)
        return self.modelo.predict(X_scaled).round(5)
    
    def comparar_ols_ridge(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Compara OLS e Ridge."""
        import statsmodels.api as sm
        
        X_const = sm.add_constant(X)
        ols = sm.OLS(y, X_const).fit()
        
        ridge = self.ajustar_cv(X, y)
        
        return {
            'ols_coeficientes': {k: round(v, 5) for k, v in ols.params.items()},
            'ridge_coeficientes': ridge['coeficientes'],
            'ols_r2': round(ols.rsquared, 5),
            'ridge_r2': ridge['r_quadrado'],
            'alpha_ridge': ridge['alpha_otimo']
        }
