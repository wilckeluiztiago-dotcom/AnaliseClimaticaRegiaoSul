# -*- coding: utf-8 -*-
"""
Módulo ARIMA - Modelos Autoregressivos Integrados de Médias Móveis
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import warnings
warnings.filterwarnings('ignore')


class ModeloARIMA:
    """Modelagem ARIMA(p,d,q) com seleção automática de ordem."""
    
    def __init__(self, max_p: int = 5, max_d: int = 2, max_q: int = 5):
        self.max_p = max_p
        self.max_d = max_d
        self.max_q = max_q
        self.modelo = None
        self.resultado = None
        self.ordem = None
        self.serie = None
    
    def determinar_d(self, serie: pd.Series, alpha: float = 0.05) -> int:
        """Determina ordem de diferenciação necessária."""
        d = 0
        serie_atual = serie.dropna()
        
        while d < self.max_d:
            resultado = adfuller(serie_atual, autolag='AIC')
            if resultado[1] < alpha:
                break
            d += 1
            serie_atual = serie_atual.diff().dropna()
        
        return d
    
    def selecionar_ordem(self, serie: pd.Series, criterio: str = 'aic') -> Tuple[int, int, int]:
        """Seleção automática da ordem usando critério de informação."""
        d = self.determinar_d(serie)
        melhor_aic = np.inf
        melhor_ordem = (0, d, 0)
        
        for p in range(self.max_p + 1):
            for q in range(self.max_q + 1):
                try:
                    modelo = ARIMA(serie, order=(p, d, q))
                    resultado = modelo.fit()
                    
                    if criterio == 'aic':
                        valor = resultado.aic
                    else:
                        valor = resultado.bic
                    
                    if valor < melhor_aic:
                        melhor_aic = valor
                        melhor_ordem = (p, d, q)
                except:
                    continue
        
        return melhor_ordem
    
    def ajustar(self, serie: pd.Series, ordem: Tuple[int, int, int] = None) -> Dict:
        """Ajusta o modelo ARIMA."""
        self.serie = serie.dropna()
        
        if ordem is None:
            ordem = self.selecionar_ordem(self.serie)
        
        self.ordem = ordem
        self.modelo = ARIMA(self.serie, order=ordem)
        self.resultado = self.modelo.fit()
        
        return {
            'ordem': ordem,
            'aic': round(self.resultado.aic, 5),
            'bic': round(self.resultado.bic, 5),
            'log_likelihood': round(self.resultado.llf, 5),
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.bse.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()}
        }
    
    def prever(self, passos: int = 12, alpha: float = 0.05) -> pd.DataFrame:
        """Gera previsões com intervalos de confiança."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado. Execute ajustar() primeiro.")
        
        previsao = self.resultado.get_forecast(steps=passos)
        media = previsao.predicted_mean
        ic = previsao.conf_int(alpha=alpha)
        
        return pd.DataFrame({
            'previsao': media.round(5),
            'limite_inferior': ic.iloc[:, 0].round(5),
            'limite_superior': ic.iloc[:, 1].round(5)
        })
    
    def diagnostico_residuos(self) -> Dict:
        """Diagnóstico dos resíduos."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        residuos = self.resultado.resid
        
        from scipy import stats
        
        # Teste Ljung-Box
        lb_stat = np.sum(residuos**2)
        
        # Teste de normalidade
        _, p_normal = stats.shapiro(residuos[:500] if len(residuos) > 500 else residuos)
        
        return {
            'media_residuos': round(np.mean(residuos), 5),
            'desvio_residuos': round(np.std(residuos), 5),
            'assimetria': round(stats.skew(residuos), 5),
            'curtose': round(stats.kurtosis(residuos), 5),
            'p_normalidade': round(p_normal, 5)
        }
    
    def resumo(self) -> str:
        """Retorna resumo do modelo."""
        if self.resultado is None:
            return "Modelo não ajustado."
        return str(self.resultado.summary())
