# -*- coding: utf-8 -*-
"""
Módulo SARIMA - Modelo ARIMA Sazonal
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from statsmodels.tsa.statespace.sarimax import SARIMAX
import warnings
warnings.filterwarnings('ignore')


class ModeloSARIMA:
    """Modelagem SARIMA(p,d,q)(P,D,Q,m) para séries com sazonalidade."""
    
    def __init__(self, m: int = 12):
        self.m = m  # Período sazonal (12 para mensal)
        self.modelo = None
        self.resultado = None
        self.ordem = None
        self.ordem_sazonal = None
    
    def ajustar(self, serie: pd.Series, 
                ordem: Tuple[int, int, int] = (1, 1, 1),
                ordem_sazonal: Tuple[int, int, int, int] = (1, 1, 1, 12)) -> Dict:
        """Ajusta o modelo SARIMA."""
        self.ordem = ordem
        self.ordem_sazonal = ordem_sazonal
        
        self.modelo = SARIMAX(
            serie,
            order=ordem,
            seasonal_order=ordem_sazonal,
            enforce_stationarity=False,
            enforce_invertibility=False
        )
        self.resultado = self.modelo.fit(disp=False)
        
        return {
            'ordem': ordem,
            'ordem_sazonal': ordem_sazonal,
            'aic': round(self.resultado.aic, 5),
            'bic': round(self.resultado.bic, 5),
            'hqic': round(self.resultado.hqic, 5),
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()}
        }
    
    def selecionar_melhor_modelo(self, serie: pd.Series, 
                                  ordens_testar: list = None) -> Dict:
        """Testa múltiplas especificações e seleciona a melhor."""
        if ordens_testar is None:
            ordens_testar = [
                ((1,1,1), (1,1,1,12)),
                ((1,1,0), (1,1,0,12)),
                ((0,1,1), (0,1,1,12)),
                ((1,1,1), (0,1,1,12)),
                ((2,1,1), (1,1,1,12))
            ]
        
        melhor_aic = np.inf
        melhor_resultado = None
        
        for ordem, ordem_sazonal in ordens_testar:
            try:
                resultado = self.ajustar(serie, ordem, ordem_sazonal)
                if resultado['aic'] < melhor_aic:
                    melhor_aic = resultado['aic']
                    melhor_resultado = resultado
            except:
                continue
        
        return melhor_resultado
    
    def prever(self, passos: int = 24, alpha: float = 0.05) -> pd.DataFrame:
        """Gera previsões."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        previsao = self.resultado.get_forecast(steps=passos)
        media = previsao.predicted_mean
        ic = previsao.conf_int(alpha=alpha)
        
        return pd.DataFrame({
            'previsao': media.round(5),
            'limite_inferior': ic.iloc[:, 0].round(5),
            'limite_superior': ic.iloc[:, 1].round(5)
        })
    
    def decomposicao_sazonal(self, serie: pd.Series) -> Dict:
        """Decompõe a série em tendência, sazonalidade e resíduo."""
        from statsmodels.tsa.seasonal import seasonal_decompose
        
        decomp = seasonal_decompose(serie, period=self.m)
        
        return {
            'tendencia': decomp.trend.dropna().round(5).to_dict(),
            'sazonal': decomp.seasonal.round(5).to_dict(),
            'residuo': decomp.resid.dropna().round(5).to_dict(),
            'forca_sazonal': round(1 - np.var(decomp.resid.dropna()) / np.var(serie - decomp.trend.fillna(0)), 4)
        }
    
    def diagnostico(self) -> Dict:
        """Diagnóstico do modelo."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        from scipy import stats
        residuos = self.resultado.resid
        
        return {
            'media_residuos': round(np.mean(residuos), 5),
            'desvio_residuos': round(np.std(residuos), 5),
            'durbin_watson': round(2 * (1 - np.corrcoef(residuos[:-1], residuos[1:])[0,1]), 5),
            'assimetria': round(stats.skew(residuos), 5),
            'curtose': round(stats.kurtosis(residuos), 5)
        }
