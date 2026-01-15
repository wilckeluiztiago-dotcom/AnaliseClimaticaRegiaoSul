# -*- coding: utf-8 -*-
"""
Módulo de Funções Estatísticas
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from scipy import stats
from typing import Tuple, Dict, Optional


class Estatisticas:
    """Funções estatísticas auxiliares."""
    
    @staticmethod
    def media(dados: np.ndarray) -> float:
        """Calcula a média."""
        return float(np.nanmean(dados))
    
    @staticmethod
    def mediana(dados: np.ndarray) -> float:
        """Calcula a mediana."""
        return float(np.nanmedian(dados))
    
    @staticmethod
    def variancia(dados: np.ndarray, ddof: int = 1) -> float:
        """Calcula a variância."""
        return float(np.nanvar(dados, ddof=ddof))
    
    @staticmethod
    def desvio_padrao(dados: np.ndarray, ddof: int = 1) -> float:
        """Calcula o desvio padrão."""
        return float(np.nanstd(dados, ddof=ddof))
    
    @staticmethod
    def coeficiente_variacao(dados: np.ndarray) -> float:
        """Calcula o coeficiente de variação (%)."""
        media = np.nanmean(dados)
        if media == 0:
            return np.nan
        return float(np.nanstd(dados) / media * 100)
    
    @staticmethod
    def assimetria(dados: np.ndarray) -> float:
        """Calcula a assimetria (skewness)."""
        return float(stats.skew(dados, nan_policy='omit'))
    
    @staticmethod
    def curtose(dados: np.ndarray) -> float:
        """Calcula a curtose."""
        return float(stats.kurtosis(dados, nan_policy='omit'))
    
    @staticmethod
    def percentil(dados: np.ndarray, q: float) -> float:
        """Calcula o percentil q."""
        return float(np.nanpercentile(dados, q))
    
    @staticmethod
    def intervalo_confianca(dados: np.ndarray, confianca: float = 0.95) -> Tuple[float, float]:
        """Calcula o intervalo de confiança para a média."""
        n = len(dados[~np.isnan(dados)])
        media = np.nanmean(dados)
        erro = stats.sem(dados, nan_policy='omit')
        h = erro * stats.t.ppf((1 + confianca) / 2, n - 1)
        return (float(media - h), float(media + h))
    
    @staticmethod
    def teste_normalidade(dados: np.ndarray) -> Dict[str, float]:
        """Teste de normalidade Shapiro-Wilk."""
        dados_limpos = dados[~np.isnan(dados)]
        if len(dados_limpos) > 5000:
            dados_limpos = np.random.choice(dados_limpos, 5000, replace=False)
        estatistica, p_valor = stats.shapiro(dados_limpos)
        return {'estatistica': float(estatistica), 'p_valor': float(p_valor)}
    
    @staticmethod
    def teste_t(grupo1: np.ndarray, grupo2: np.ndarray) -> Dict[str, float]:
        """Teste t de Student para duas amostras independentes."""
        t, p = stats.ttest_ind(grupo1, grupo2, nan_policy='omit')
        return {'estatistica_t': float(t), 'p_valor': float(p)}
    
    @staticmethod
    def correlacao(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Calcula correlação de Pearson."""
        mask = ~(np.isnan(x) | np.isnan(y))
        r, p = stats.pearsonr(x[mask], y[mask])
        return {'correlacao': float(r), 'p_valor': float(p)}
    
    @staticmethod
    def matriz_correlacao(df: pd.DataFrame) -> pd.DataFrame:
        """Calcula matriz de correlação."""
        return df.corr()
    
    @staticmethod
    def resumo_estatistico(dados: np.ndarray) -> Dict[str, float]:
        """Retorna resumo estatístico completo."""
        return {
            'n': int(len(dados[~np.isnan(dados)])),
            'media': float(np.nanmean(dados)),
            'mediana': float(np.nanmedian(dados)),
            'desvio_padrao': float(np.nanstd(dados)),
            'minimo': float(np.nanmin(dados)),
            'maximo': float(np.nanmax(dados)),
            'amplitude': float(np.nanmax(dados) - np.nanmin(dados)),
            'q25': float(np.nanpercentile(dados, 25)),
            'q75': float(np.nanpercentile(dados, 75)),
            'iqr': float(np.nanpercentile(dados, 75) - np.nanpercentile(dados, 25)),
            'assimetria': float(stats.skew(dados, nan_policy='omit')),
            'curtose': float(stats.kurtosis(dados, nan_policy='omit'))
        }
    
    @staticmethod
    def rmse(observado: np.ndarray, previsto: np.ndarray) -> float:
        """Root Mean Square Error."""
        return float(np.sqrt(np.nanmean((observado - previsto) ** 2)))
    
    @staticmethod
    def mae(observado: np.ndarray, previsto: np.ndarray) -> float:
        """Mean Absolute Error."""
        return float(np.nanmean(np.abs(observado - previsto)))
    
    @staticmethod
    def mape(observado: np.ndarray, previsto: np.ndarray) -> float:
        """Mean Absolute Percentage Error."""
        mask = observado != 0
        return float(np.nanmean(np.abs((observado[mask] - previsto[mask]) / observado[mask])) * 100)
    
    @staticmethod
    def r_quadrado(observado: np.ndarray, previsto: np.ndarray) -> float:
        """Coeficiente de determinação R²."""
        ss_res = np.nansum((observado - previsto) ** 2)
        ss_tot = np.nansum((observado - np.nanmean(observado)) ** 2)
        return float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
