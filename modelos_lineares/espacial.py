# -*- coding: utf-8 -*-
"""
Módulo de Econometria Espacial
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from scipy import sparse
import warnings
warnings.filterwarnings('ignore')


class ModeloEspacial:
    """Modelos espaciais para dependência geográfica."""
    
    def __init__(self):
        self.W = None
        self.resultado = None
    
    def criar_matriz_vizinhanca(self, coordenadas: pd.DataFrame,
                                metodo: str = 'knn', k: int = 3) -> np.ndarray:
        """Cria matriz de pesos espaciais."""
        n = len(coordenadas)
        W = np.zeros((n, n))
        
        if metodo == 'knn':
            from scipy.spatial import distance
            coords = coordenadas[['latitude', 'longitude']].values
            dist = distance.cdist(coords, coords)
            
            for i in range(n):
                indices = np.argsort(dist[i])[1:k+1]
                W[i, indices] = 1
        
        elif metodo == 'rainha':
            # Vizinhança tipo rainha (adjacência)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        d = np.sqrt((coordenadas.iloc[i]['latitude'] - coordenadas.iloc[j]['latitude'])**2 +
                                   (coordenadas.iloc[i]['longitude'] - coordenadas.iloc[j]['longitude'])**2)
                        if d < 3:  # ~3 graus de distância
                            W[i, j] = 1
        
        # Normalização por linha
        row_sums = W.sum(axis=1)
        W = W / row_sums[:, np.newaxis]
        W = np.nan_to_num(W)
        
        self.W = W
        return W
    
    def teste_moran(self, y: np.ndarray, W: np.ndarray = None) -> Dict:
        """Teste I de Moran para autocorrelação espacial."""
        if W is None:
            W = self.W
        
        n = len(y)
        y_demeaned = y - np.mean(y)
        
        num = n * (y_demeaned @ W @ y_demeaned)
        den = np.sum(W) * np.sum(y_demeaned**2)
        
        I = num / den if den != 0 else 0
        
        # Esperança e variância sob H0
        E_I = -1 / (n - 1)
        
        # Variância simplificada
        S0 = np.sum(W)
        S1 = 0.5 * np.sum((W + W.T)**2)
        S2 = np.sum((W.sum(axis=0) + W.sum(axis=1))**2)
        
        b2 = n * np.sum(y_demeaned**4) / (np.sum(y_demeaned**2)**2)
        
        V_I = (n**2 * S1 - n * S2 + 3 * S0**2) / (S0**2 * (n**2 - 1)) - E_I**2
        
        Z = (I - E_I) / np.sqrt(V_I) if V_I > 0 else 0
        
        from scipy import stats
        p_valor = 2 * (1 - stats.norm.cdf(abs(Z)))
        
        return {
            'I_moran': round(I, 5),
            'esperado': round(E_I, 5),
            'variancia': round(V_I, 5),
            'z_score': round(Z, 5),
            'p_valor': round(p_valor, 5),
            'autocorrelacao_espacial': p_valor < 0.05
        }
    
    def ajustar_sar(self, y: np.ndarray, X: np.ndarray, 
                    W: np.ndarray = None) -> Dict:
        """Ajusta modelo SAR (Spatial Autoregressive)."""
        if W is None:
            W = self.W
        
        n = len(y)
        
        # Estimação por máxima verossimilhança simplificada
        # y = ρWy + Xβ + ε
        
        from scipy.optimize import minimize
        
        def neg_log_lik(rho):
            A = np.eye(n) - rho * W
            try:
                det_A = np.abs(np.linalg.det(A))
                y_tilde = A @ y
                beta = np.linalg.lstsq(X, y_tilde, rcond=None)[0]
                resid = y_tilde - X @ beta
                sigma2 = np.sum(resid**2) / n
                ll = n * np.log(det_A) - n/2 * np.log(sigma2) - n/2
                return -ll
            except:
                return np.inf
        
        rho_opt = minimize(neg_log_lik, 0, bounds=[(-0.99, 0.99)]).x[0]
        
        A = np.eye(n) - rho_opt * W
        y_tilde = A @ y
        beta = np.linalg.lstsq(X, y_tilde, rcond=None)[0]
        
        return {
            'metodo': 'SAR',
            'rho': round(rho_opt, 5),
            'coeficientes': [round(b, 5) for b in beta]
        }
    
    def ajustar_sem(self, y: np.ndarray, X: np.ndarray,
                    W: np.ndarray = None) -> Dict:
        """Ajusta modelo SEM (Spatial Error Model)."""
        if W is None:
            W = self.W
        
        n = len(y)
        
        # Estimação OLS inicial
        beta_ols = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta_ols
        
        # Estimar lambda via GMM simplificado
        Wresid = W @ resid
        lambda_hat = np.sum(resid * Wresid) / np.sum(Wresid**2) if np.sum(Wresid**2) > 0 else 0
        lambda_hat = np.clip(lambda_hat, -0.99, 0.99)
        
        # Re-estimar com lambda
        A = np.eye(n) - lambda_hat * W
        y_tilde = A @ y
        X_tilde = A @ X
        beta = np.linalg.lstsq(X_tilde, y_tilde, rcond=None)[0]
        
        return {
            'metodo': 'SEM',
            'lambda': round(lambda_hat, 5),
            'coeficientes': [round(b, 5) for b in beta]
        }
    
    def resumo_espacial(self, y: np.ndarray, X: np.ndarray, 
                        W: np.ndarray = None) -> Dict:
        """Resumo completo da análise espacial."""
        if W is None:
            W = self.W
        
        return {
            'teste_moran': self.teste_moran(y, W),
            'modelo_sar': self.ajustar_sar(y, X, W),
            'modelo_sem': self.ajustar_sem(y, X, W)
        }
