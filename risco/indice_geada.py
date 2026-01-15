# -*- coding: utf-8 -*-
"""
Módulo de Índice de Geada
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class IndiceGeada:
    """Cálculo de risco de geada para agricultura."""
    
    CATEGORIAS = {
        'fraca': (0, 3),
        'moderada': (-3, 0),
        'forte': (-6, -3),
        'severa': (-np.inf, -6)
    }
    
    def __init__(self):
        self.limiar_geada = 2  # °C
    
    def identificar_geadas(self, temp_minima: pd.Series,
                          limiar: float = None) -> pd.DataFrame:
        """Identifica eventos de geada."""
        limiar = limiar or self.limiar_geada
        
        geadas = temp_minima[temp_minima <= limiar]
        
        df = pd.DataFrame({
            'data': geadas.index,
            'temperatura': geadas.values,
            'intensidade': pd.cut(geadas.values,
                                 bins=[-np.inf, -6, -3, 0, 3],
                                 labels=['severa', 'forte', 'moderada', 'fraca'])
        })
        
        return df
    
    def calcular_dias_geada(self, temp_minima: pd.Series) -> Dict:
        """Calcula estatísticas de dias com geada."""
        geadas = temp_minima <= self.limiar_geada
        
        # Por ano
        if hasattr(temp_minima.index, 'year'):
            por_ano = geadas.groupby(temp_minima.index.year).sum()
        else:
            por_ano = pd.Series([geadas.sum()])
        
        return {
            'total_dias': int(geadas.sum()),
            'media_anual': round(por_ano.mean(), 2),
            'max_anual': int(por_ano.max()),
            'min_anual': int(por_ano.min())
        }
    
    def calcular_probabilidade_geada(self, temp_minima: pd.Series) -> Dict:
        """Calcula probabilidade de geada por mês."""
        if not hasattr(temp_minima.index, 'month'):
            return {}
        
        prob_mensal = {}
        for mes in range(1, 13):
            dados_mes = temp_minima[temp_minima.index.month == mes]
            prob = (dados_mes <= self.limiar_geada).mean()
            prob_mensal[mes] = round(prob, 4)
        
        return prob_mensal
    
    def calcular_graus_dia_frio(self, temp_minima: pd.Series, 
                                base: float = 10) -> pd.Series:
        """Calcula graus-dia de frio acumulados."""
        gdf = base - temp_minima
        gdf = gdf.clip(lower=0)
        
        return gdf.cumsum().round(2)
    
    def periodo_livre_geada(self, temp_minima: pd.Series) -> Dict:
        """Calcula período livre de geada."""
        geadas = temp_minima[temp_minima <= self.limiar_geada]
        
        if len(geadas) == 0:
            return {'periodo_livre': 365, 'ultima_geada': None, 'primeira_geada': None}
        
        # Por ano
        resultados = []
        for ano in temp_minima.index.year.unique():
            dados_ano = temp_minima[temp_minima.index.year == ano]
            geadas_ano = dados_ano[dados_ano <= self.limiar_geada]
            
            if len(geadas_ano) >= 2:
                ultima_primavera = geadas_ano[geadas_ano.index.month <= 6].index.max()
                primeira_outono = geadas_ano[geadas_ano.index.month >= 6].index.min()
                
                if pd.notna(ultima_primavera) and pd.notna(primeira_outono):
                    periodo = (primeira_outono - ultima_primavera).days
                    resultados.append(periodo)
        
        return {
            'periodo_livre_medio': round(np.mean(resultados), 1) if resultados else 365,
            'periodo_livre_min': min(resultados) if resultados else 365
        }
    
    def mapa_risco_geada(self, dados_estados: Dict[str, pd.Series]) -> Dict:
        """Calcula risco de geada por estado."""
        risco = {}
        
        for estado, temp in dados_estados.items():
            dias = self.calcular_dias_geada(temp)
            
            # Score baseado em frequência e intensidade
            freq_norm = min(dias['media_anual'] / 30, 1)
            intensidade = (temp[temp <= 0].mean() if len(temp[temp <= 0]) > 0 else 0)
            intensidade_norm = min(abs(intensidade) / 10, 1)
            
            risco[estado] = {
                'dias_geada_ano': dias['media_anual'],
                'temp_min_media': round(temp.min(), 2),
                'score_risco': round((freq_norm + intensidade_norm) / 2, 4)
            }
        
        return risco
