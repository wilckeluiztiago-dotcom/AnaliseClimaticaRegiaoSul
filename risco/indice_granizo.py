# -*- coding: utf-8 -*-
"""
Módulo de Índice de Granizo
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class IndiceGranizo:
    """Cálculo de risco de granizo."""
    
    def __init__(self):
        self.prob_base = {'RS': 0.08, 'SC': 0.06, 'PR': 0.07}
    
    def gerar_eventos_granizo(self, anos: int = 25, estado: str = 'RS') -> pd.DataFrame:
        """Gera eventos sintéticos de granizo."""
        np.random.seed(48 + hash(estado) % 100)
        
        datas = pd.date_range('2000-01-01', periods=anos*365, freq='D')
        prob = self.prob_base.get(estado, 0.07) / 365
        
        eventos = np.random.binomial(1, prob, len(datas))
        
        df = pd.DataFrame({'data': datas, 'ocorrencia': eventos})
        df = df[df['ocorrencia'] == 1].copy()
        
        df['diametro_cm'] = np.random.exponential(1.5, len(df))
        df['categoria'] = pd.cut(df['diametro_cm'],
                                bins=[0, 1, 2, 4, np.inf],
                                labels=['pequeno', 'medio', 'grande', 'gigante'])
        
        return df
    
    def calcular_frequencia(self, eventos: pd.DataFrame) -> Dict:
        """Calcula frequência de eventos de granizo."""
        n_anos = (eventos['data'].max() - eventos['data'].min()).days / 365
        
        return {
            'total_eventos': len(eventos),
            'eventos_ano': round(len(eventos) / n_anos, 2) if n_anos > 0 else 0,
            'por_categoria': eventos['categoria'].value_counts().to_dict()
        }
    
    def calcular_risco_agricola(self, eventos: pd.DataFrame,
                                 cultura: str = 'soja') -> Dict:
        """Calcula risco de dano agrícola por granizo."""
        # Meses críticos por cultura
        meses_criticos = {
            'soja': [1, 2, 3, 12],
            'milho': [1, 2, 10, 11, 12],
            'trigo': [7, 8, 9, 10]
        }
        
        eventos_criticos = eventos[eventos['data'].dt.month.isin(meses_criticos.get(cultura, []))]
        
        # Score de dano baseado em tamanho
        dano_peso = {'pequeno': 0.1, 'medio': 0.3, 'grande': 0.6, 'gigante': 1.0}
        dano_total = sum(dano_peso.get(cat, 0) for cat in eventos_criticos['categoria'])
        
        return {
            'cultura': cultura,
            'eventos_periodo_critico': len(eventos_criticos),
            'score_dano': round(dano_total / max(len(eventos_criticos), 1), 3)
        }
    
    def mapa_risco_granizo(self) -> Dict:
        """Calcula risco de granizo por estado."""
        risco = {}
        
        for estado in ['RS', 'SC', 'PR']:
            eventos = self.gerar_eventos_granizo(estado=estado)
            freq = self.calcular_frequencia(eventos)
            
            score = min(freq['eventos_ano'] / 5 + 
                       eventos['diametro_cm'].mean() / 5, 1)
            
            risco[estado] = {
                'eventos_ano': freq['eventos_ano'],
                'diametro_medio': round(eventos['diametro_cm'].mean(), 2),
                'score_risco': round(score, 4)
            }
        
        return risco
