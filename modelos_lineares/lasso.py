# -*- coding: utf-8 -*-
"""
Módulo LASSO - Regressão com Regularização L1
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.linear_model import Lasso, LassoCV
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class ModeloLASSO:
    """Regressão LASSO para seleção de variáveis."""
    
    def __init__(self):
        self.modelo = None
        self.scaler = StandardScaler()
        self.alpha_otimo = None
    
    def ajustar(self, X: pd.DataFrame, y: pd.Series, alpha: float = 1.0) -> Dict:
        """Ajusta LASSO com alpha fixo."""
        X_scaled = self.scaler.fit_transform(X)
        
        self.modelo = Lasso(alpha=alpha, max_iter=10000)
        self.modelo.fit(X_scaled, y)
        
        y_pred = self.modelo.predict(X_scaled)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        
        variaveis_selecionadas = [col for col, c in zip(X.columns, self.modelo.coef_) if abs(c) > 1e-10]
        
        return {
            'alpha': alpha,
            'intercepto': round(self.modelo.intercept_, 5),
            'coeficientes': {col: round(c, 5) for col, c in zip(X.columns, self.modelo.coef_)},
            'r_quadrado': round(r2, 5),
            'variaveis_selecionadas': variaveis_selecionadas,
            'n_variaveis': len(variaveis_selecionadas),
            'norma_l1': round(np.sum(np.abs(self.modelo.coef_)), 5)
        }
    
    def ajustar_cv(self, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict:
        """Ajusta LASSO com validação cruzada."""
        X_scaled = self.scaler.fit_transform(X)
        
        self.modelo = LassoCV(cv=cv, max_iter=10000)
        self.modelo.fit(X_scaled, y)
        
        self.alpha_otimo = self.modelo.alpha_
        
        y_pred = self.modelo.predict(X_scaled)
        ss_res = np.sum((y - y_pred)**2)
        ss_tot = np.sum((y - y.mean())**2)
        r2 = 1 - ss_res/ss_tot if ss_tot > 0 else 0
        
        variaveis_selecionadas = [col for col, c in zip(X.columns, self.modelo.coef_) if abs(c) > 1e-10]
        
        return {
            'alpha_otimo': round(self.alpha_otimo, 6),
            'intercepto': round(self.modelo.intercept_, 5),
            'coeficientes': {col: round(c, 5) for col, c in zip(X.columns, self.modelo.coef_)},
            'r_quadrado': round(r2, 5),
            'variaveis_selecionadas': variaveis_selecionadas,
            'n_variaveis': len(variaveis_selecionadas)
        }
    
    def calcular_path(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Calcula trajetória dos coeficientes."""
        from sklearn.linear_model import lasso_path
        
        X_scaled = self.scaler.fit_transform(X)
        alphas, coefs, _ = lasso_path(X_scaled, y)
        
        return {
            'alphas': [round(a, 6) for a in alphas],
            'coeficientes': {
                col: [round(c, 5) for c in coefs[i]]
                for i, col in enumerate(X.columns)
            }
        }
    
    def selecao_variaveis(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Retorna ranking de importância das variáveis."""
        resultado = self.ajustar_cv(X, y)
        
        importancia = {
            col: abs(c) for col, c in resultado['coeficientes'].items()
        }
        ranking = sorted(importancia.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'ranking': {col: {'importancia': round(imp, 5), 'posicao': i+1} 
                       for i, (col, imp) in enumerate(ranking)},
            'variaveis_eliminadas': [col for col, imp in ranking if imp < 1e-10]
        }
    
    def prever(self, X_novo: pd.DataFrame) -> np.ndarray:
        """Gera previsões."""
        if self.modelo is None:
            raise ValueError("Modelo não ajustado.")
        
        X_scaled = self.scaler.transform(X_novo)
        return self.modelo.predict(X_scaled).round(5)
