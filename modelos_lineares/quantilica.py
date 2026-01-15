# -*- coding: utf-8 -*-
"""
Módulo Regressão Quantílica
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg
import warnings
warnings.filterwarnings('ignore')


class RegressaoQuantilica:
    """Regressão quantílica para análise de extremos climáticos."""
    
    def __init__(self):
        self.modelos = {}
        self.resultados = {}
    
    def ajustar(self, X: pd.DataFrame, y: pd.Series, quantil: float = 0.5) -> Dict:
        """Ajusta regressão para um quantil específico."""
        X_const = sm.add_constant(X)
        
        modelo = QuantReg(y, X_const)
        resultado = modelo.fit(q=quantil)
        
        self.modelos[quantil] = modelo
        self.resultados[quantil] = resultado
        
        return {
            'quantil': quantil,
            'coeficientes': {k: round(v, 5) for k, v in resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in resultado.bse.items()},
            'p_valores': {k: round(v, 5) for k, v in resultado.pvalues.items()},
            'pseudo_r2': round(resultado.prsquared, 5)
        }
    
    def ajustar_multiplos(self, X: pd.DataFrame, y: pd.Series, 
                          quantis: List[float] = None) -> Dict:
        """Ajusta para múltiplos quantis."""
        if quantis is None:
            quantis = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
        
        resultados = {}
        for q in quantis:
            resultados[q] = self.ajustar(X, y, q)
        
        return resultados
    
    def comparar_quantis(self, X: pd.DataFrame, y: pd.Series, 
                        variavel: str) -> Dict:
        """Compara coeficientes através dos quantis."""
        quantis = [0.10, 0.25, 0.50, 0.75, 0.90]
        resultados = self.ajustar_multiplos(X, y, quantis)
        
        coefs = {q: resultados[q]['coeficientes'].get(variavel, 0) for q in quantis}
        
        return {
            'variavel': variavel,
            'coeficientes_por_quantil': coefs,
            'heterogeneidade': max(coefs.values()) - min(coefs.values()) > 0.1 * abs(coefs.get(0.5, 1))
        }
    
    def prever(self, X_novo: pd.DataFrame, quantil: float = 0.5) -> np.ndarray:
        """Previsões para um quantil."""
        if quantil not in self.resultados:
            raise ValueError(f"Quantil {quantil} não ajustado.")
        
        X_const = sm.add_constant(X_novo)
        return self.resultados[quantil].predict(X_const).round(5)
    
    def intervalo_quantilico(self, X_novo: pd.DataFrame, 
                             alpha: float = 0.05) -> pd.DataFrame:
        """Intervalo de previsão usando quantis."""
        q_inf = alpha / 2
        q_sup = 1 - alpha / 2
        
        if q_inf not in self.resultados:
            raise ValueError("Ajuste o modelo para os quantis necessários.")
        
        X_const = sm.add_constant(X_novo)
        
        return pd.DataFrame({
            'limite_inferior': self.resultados[q_inf].predict(X_const).round(5),
            'mediana': self.resultados[0.5].predict(X_const).round(5),
            'limite_superior': self.resultados[q_sup].predict(X_const).round(5)
        })
    
    def analise_extremos(self, X: pd.DataFrame, y: pd.Series) -> Dict:
        """Análise focada em extremos (caudas da distribuição)."""
        extremos = self.ajustar_multiplos(X, y, [0.05, 0.10, 0.90, 0.95])
        mediana = self.ajustar(X, y, 0.5)
        
        return {
            'cauda_inferior': {
                'q05': extremos[0.05]['coeficientes'],
                'q10': extremos[0.10]['coeficientes']
            },
            'mediana': mediana['coeficientes'],
            'cauda_superior': {
                'q90': extremos[0.90]['coeficientes'],
                'q95': extremos[0.95]['coeficientes']
            }
        }
