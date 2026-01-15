# -*- coding: utf-8 -*-
"""
Módulo de Decomposição de Séries Temporais
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from statsmodels.tsa.seasonal import seasonal_decompose, STL
import warnings
warnings.filterwarnings('ignore')


class Decomposicao:
    """Decomposição de séries temporais em componentes."""
    
    def __init__(self, periodo: int = 12):
        self.periodo = periodo
        self.resultado = None
    
    def classica(self, serie: pd.Series, modelo: str = 'additive') -> Dict:
        """Decomposição clássica (aditiva ou multiplicativa)."""
        decomp = seasonal_decompose(serie, period=self.periodo, model=modelo)
        self.resultado = decomp
        
        return {
            'tendencia': decomp.trend.dropna().round(5).to_dict(),
            'sazonal': decomp.seasonal.round(5).to_dict(),
            'residuo': decomp.resid.dropna().round(5).to_dict(),
            'modelo': modelo,
            'periodo': self.periodo
        }
    
    def stl(self, serie: pd.Series, robust: bool = True) -> Dict:
        """Decomposição STL (Seasonal and Trend decomposition using Loess)."""
        stl = STL(serie, period=self.periodo, robust=robust)
        resultado = stl.fit()
        self.resultado = resultado
        
        # Calcular força da sazonalidade e tendência
        var_resid = np.var(resultado.resid)
        var_sazonal = np.var(resultado.seasonal)
        var_tendencia = np.var(resultado.trend)
        
        forca_sazonal = max(0, 1 - var_resid / (var_resid + var_sazonal))
        forca_tendencia = max(0, 1 - var_resid / (var_resid + var_tendencia))
        
        return {
            'tendencia': resultado.trend.round(5).to_dict(),
            'sazonal': resultado.seasonal.round(5).to_dict(),
            'residuo': resultado.resid.round(5).to_dict(),
            'forca_sazonal': round(forca_sazonal, 4),
            'forca_tendencia': round(forca_tendencia, 4),
            'robusto': robust
        }
    
    def extrair_componentes(self) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Extrai componentes da última decomposição."""
        if self.resultado is None:
            raise ValueError("Execute decomposicao primeiro.")
        
        return (
            pd.Series(self.resultado.trend),
            pd.Series(self.resultado.seasonal),
            pd.Series(self.resultado.resid)
        )
    
    def indices_sazonais(self, serie: pd.Series) -> Dict:
        """Calcula índices sazonais mensais."""
        decomp = seasonal_decompose(serie, period=self.periodo)
        
        # Média sazonal por mês
        sazonal = decomp.seasonal
        if hasattr(sazonal.index, 'month'):
            indices = sazonal.groupby(sazonal.index.month).mean()
        else:
            indices = sazonal.groupby(np.arange(len(sazonal)) % self.periodo).mean()
        
        return {f'mes_{i+1}': round(v, 4) for i, v in enumerate(indices)}
    
    def dessazonalizar(self, serie: pd.Series, modelo: str = 'additive') -> pd.Series:
        """Remove componente sazonal da série."""
        decomp = seasonal_decompose(serie, period=self.periodo, model=modelo)
        
        if modelo == 'additive':
            return (serie - decomp.seasonal).round(5)
        else:
            return (serie / decomp.seasonal).round(5)
    
    def detectar_anomalias(self, serie: pd.Series, limiar: float = 3.0) -> Dict:
        """Detecta anomalias usando resíduos da decomposição STL."""
        stl = STL(serie, period=self.periodo, robust=True)
        resultado = stl.fit()
        
        resid = resultado.resid
        z_scores = np.abs((resid - resid.mean()) / resid.std())
        anomalias = z_scores > limiar
        
        return {
            'n_anomalias': int(anomalias.sum()),
            'pct_anomalias': round(anomalias.mean() * 100, 2),
            'indices_anomalias': list(serie.index[anomalias]),
            'valores_anomalos': serie[anomalias].round(5).to_dict()
        }
