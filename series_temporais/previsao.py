# -*- coding: utf-8 -*-
"""
Módulo de Previsão
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, List
from sklearn.metrics import mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


class GeradorPrevisao:
    """Geração de previsões com múltiplos modelos."""
    
    def __init__(self, horizonte: int = 24):
        self.horizonte = horizonte
        self.previsoes = {}
        self.metricas = {}
    
    def prever_naive(self, serie: pd.Series, passos: int = None) -> pd.DataFrame:
        """Previsão naive (último valor)."""
        passos = passos or self.horizonte
        ultimo_valor = serie.iloc[-1]
        
        if hasattr(serie.index, 'freq') and serie.index.freq:
            datas = pd.date_range(start=serie.index[-1], periods=passos + 1, freq=serie.index.freq)[1:]
        else:
            datas = range(passos)
        
        return pd.DataFrame({
            'previsao': [ultimo_valor] * passos
        }, index=datas)
    
    def prever_snaive(self, serie: pd.Series, periodo: int = 12, passos: int = None) -> pd.DataFrame:
        """Previsão naive sazonal."""
        passos = passos or self.horizonte
        
        previsoes = []
        for i in range(passos):
            idx = -periodo + (i % periodo)
            previsoes.append(serie.iloc[idx])
        
        return pd.DataFrame({'previsao': previsoes})
    
    def prever_media_movel(self, serie: pd.Series, janela: int = 12, 
                          passos: int = None) -> pd.DataFrame:
        """Previsão por média móvel."""
        passos = passos or self.horizonte
        media = serie.iloc[-janela:].mean()
        
        return pd.DataFrame({'previsao': [round(media, 5)] * passos})
    
    def prever_suavizacao_exponencial(self, serie: pd.Series, alpha: float = 0.3,
                                       passos: int = None) -> pd.DataFrame:
        """Previsão por suavização exponencial simples."""
        passos = passos or self.horizonte
        
        # Calcular nível atual
        nivel = serie.iloc[0]
        for valor in serie.iloc[1:]:
            nivel = alpha * valor + (1 - alpha) * nivel
        
        return pd.DataFrame({'previsao': [round(nivel, 5)] * passos})
    
    def prever_holt_winters(self, serie: pd.Series, periodo: int = 12,
                           passos: int = None) -> pd.DataFrame:
        """Previsão Holt-Winters (tripla exponencial)."""
        from statsmodels.tsa.holtwinters import ExponentialSmoothing
        
        passos = passos or self.horizonte
        
        modelo = ExponentialSmoothing(
            serie,
            seasonal_periods=periodo,
            trend='add',
            seasonal='add'
        )
        resultado = modelo.fit()
        previsao = resultado.forecast(passos)
        
        return pd.DataFrame({'previsao': previsao.round(5)})
    
    def validacao_cruzada_temporal(self, serie: pd.Series, modelo_func, 
                                   n_splits: int = 5, 
                                   horizonte: int = 12) -> Dict:
        """Validação cruzada para séries temporais (expanding window)."""
        n = len(serie)
        tamanho_treino_inicial = n - (n_splits * horizonte)
        
        metricas = {'rmse': [], 'mae': [], 'mape': []}
        
        for i in range(n_splits):
            fim_treino = tamanho_treino_inicial + (i * horizonte)
            treino = serie.iloc[:fim_treino]
            teste = serie.iloc[fim_treino:fim_treino + horizonte]
            
            try:
                previsao = modelo_func(treino, horizonte)
                if isinstance(previsao, pd.DataFrame):
                    previsao = previsao['previsao'].values
                
                metricas['rmse'].append(np.sqrt(mean_squared_error(teste, previsao[:len(teste)])))
                metricas['mae'].append(mean_absolute_error(teste, previsao[:len(teste)]))
                mape = np.mean(np.abs((teste - previsao[:len(teste)]) / teste)) * 100
                metricas['mape'].append(mape)
            except:
                pass
        
        return {
            'rmse_medio': round(np.mean(metricas['rmse']), 5) if metricas['rmse'] else None,
            'mae_medio': round(np.mean(metricas['mae']), 5) if metricas['mae'] else None,
            'mape_medio': round(np.mean(metricas['mape']), 2) if metricas['mape'] else None
        }
    
    def intervalo_confianca(self, previsao: pd.Series, 
                           erro_padrao: float, 
                           nivel: float = 0.95) -> pd.DataFrame:
        """Adiciona intervalos de confiança às previsões."""
        from scipy import stats
        z = stats.norm.ppf((1 + nivel) / 2)
        
        return pd.DataFrame({
            'previsao': previsao.round(5),
            'limite_inferior': (previsao - z * erro_padrao).round(5),
            'limite_superior': (previsao + z * erro_padrao).round(5)
        })
    
    def comparar_modelos(self, serie: pd.Series, modelos: Dict) -> pd.DataFrame:
        """Compara múltiplos modelos de previsão."""
        resultados = []
        
        for nome, func in modelos.items():
            try:
                metricas = self.validacao_cruzada_temporal(serie, func)
                resultados.append({
                    'modelo': nome,
                    **metricas
                })
            except:
                pass
        
        return pd.DataFrame(resultados).sort_values('rmse_medio')
