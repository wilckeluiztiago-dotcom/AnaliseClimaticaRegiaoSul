# -*- coding: utf-8 -*-
"""
Módulo de Índice de Inundação
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class IndiceInundacao:
    """Cálculo de risco de inundação."""
    
    LIMIARES = {
        'alerta': 50,      # mm/24h
        'perigo': 80,
        'emergencia': 120
    }
    
    def __init__(self):
        self.historico_eventos = []
    
    def calcular_indice_chuva_extrema(self, precipitacao: pd.Series,
                                       percentil: float = 95) -> pd.Series:
        """Calcula índice de chuva extrema."""
        limiar = np.percentile(precipitacao.dropna(), percentil)
        indice = precipitacao / limiar
        return indice.clip(upper=3).round(3)
    
    def identificar_eventos_extremos(self, precipitacao: pd.Series,
                                      limiar_mm: float = 80) -> pd.DataFrame:
        """Identifica eventos de precipitação extrema."""
        eventos = precipitacao[precipitacao > limiar_mm]
        
        df = pd.DataFrame({
            'data': eventos.index,
            'precipitacao_mm': eventos.values,
            'categoria': pd.cut(eventos.values, 
                               bins=[0, 50, 80, 120, np.inf],
                               labels=['moderado', 'alerta', 'perigo', 'emergencia'])
        })
        
        return df
    
    def calcular_periodo_retorno(self, precipitacao: pd.Series,
                                  valores: list = None) -> Dict:
        """Calcula período de retorno para eventos extremos."""
        if valores is None:
            valores = [50, 80, 100, 150, 200]
        
        precip_anual_max = precipitacao.groupby(precipitacao.index.year).max()
        n_anos = len(precip_anual_max)
        
        periodos = {}
        for valor in valores:
            n_excedencias = (precip_anual_max > valor).sum()
            if n_excedencias > 0:
                T = (n_anos + 1) / n_excedencias
            else:
                T = n_anos * 2
            periodos[f'{valor}mm'] = round(T, 1)
        
        return periodos
    
    def ajustar_gev(self, precipitacao: pd.Series) -> Dict:
        """Ajusta distribuição GEV aos máximos anuais."""
        maximos_anuais = precipitacao.groupby(precipitacao.index.year).max()
        
        params = stats.genextreme.fit(maximos_anuais)
        c, loc, scale = params
        
        # Valores para diferentes períodos de retorno
        periodos = [2, 5, 10, 25, 50, 100]
        quantis = {}
        
        for T in periodos:
            p = 1 - 1/T
            quantis[f'T{T}'] = round(stats.genextreme.ppf(p, c, loc, scale), 2)
        
        return {
            'parametros_gev': {'forma': round(c, 4), 'locacao': round(loc, 2), 'escala': round(scale, 2)},
            'quantis': quantis
        }
    
    def calcular_sfi(self, precipitacao_diaria: pd.Series, 
                     dias_consecutivos: int = 5) -> pd.Series:
        """Calcula Standardized Flood Index."""
        precip_acum = precipitacao_diaria.rolling(window=dias_consecutivos).sum()
        
        media = precip_acum.mean()
        desvio = precip_acum.std()
        
        sfi = (precip_acum - media) / desvio
        return sfi.round(3)
    
    def mapa_risco_inundacao(self, dados_estados: Dict[str, pd.Series]) -> Dict:
        """Calcula risco de inundação por estado."""
        risco = {}
        
        for estado, precip in dados_estados.items():
            eventos = self.identificar_eventos_extremos(precip)
            freq_eventos = len(eventos) / (len(precip) / 12)  # eventos por ano
            
            intensidade_media = precip[precip > 50].mean() if len(precip[precip > 50]) > 0 else 0
            
            score = min((freq_eventos / 10 + intensidade_media / 200) / 2, 1)
            
            risco[estado] = {
                'eventos_ano': round(freq_eventos, 2),
                'intensidade_media': round(intensidade_media, 2),
                'score_risco': round(score, 4)
            }
        
        return risco
