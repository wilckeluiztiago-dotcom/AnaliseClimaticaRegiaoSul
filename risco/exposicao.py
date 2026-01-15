# -*- coding: utf-8 -*-
"""
Módulo de Índice de Exposição
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class IndiceExposicao:
    """Cálculo do índice de exposição a eventos climáticos."""
    
    def __init__(self):
        self.pesos = {
            'frequencia_seca': 0.25,
            'frequencia_inundacao': 0.20,
            'frequencia_geada': 0.15,
            'frequencia_granizo': 0.10,
            'variabilidade_temp': 0.15,
            'variabilidade_precip': 0.15
        }
    
    def calcular_frequencia_eventos(self, dados_clima: Dict) -> Dict:
        """Calcula frequência de eventos extremos."""
        frequencias = {}
        
        # Seca (SPI < -1)
        if 'spi' in dados_clima:
            spi = dados_clima['spi']
            frequencias['frequencia_seca'] = (spi < -1).mean()
        else:
            frequencias['frequencia_seca'] = 0.15
        
        # Inundação (precip > P95)
        if 'precipitacao' in dados_clima:
            precip = dados_clima['precipitacao']
            p95 = precip.quantile(0.95)
            frequencias['frequencia_inundacao'] = (precip > p95).mean()
        else:
            frequencias['frequencia_inundacao'] = 0.05
        
        # Geada (temp_min < 2°C)
        if 'temperatura_minima' in dados_clima:
            temp = dados_clima['temperatura_minima']
            frequencias['frequencia_geada'] = (temp < 2).mean()
        else:
            frequencias['frequencia_geada'] = 0.10
        
        # Granizo (aproximação)
        frequencias['frequencia_granizo'] = 0.05
        
        return frequencias
    
    def calcular_variabilidade(self, dados_clima: Dict) -> Dict:
        """Calcula variabilidade climática."""
        variabilidade = {}
        
        if 'temperatura' in dados_clima:
            temp = dados_clima['temperatura']
            cv_temp = temp.std() / temp.mean()
            variabilidade['variabilidade_temp'] = min(cv_temp / 0.2, 1)
        else:
            variabilidade['variabilidade_temp'] = 0.3
        
        if 'precipitacao' in dados_clima:
            precip = dados_clima['precipitacao']
            cv_precip = precip.std() / precip.mean()
            variabilidade['variabilidade_precip'] = min(cv_precip / 0.5, 1)
        else:
            variabilidade['variabilidade_precip'] = 0.4
        
        return variabilidade
    
    def calcular_indice(self, dados_clima: Dict) -> Dict:
        """Calcula índice de exposição composto."""
        frequencias = self.calcular_frequencia_eventos(dados_clima)
        variabilidade = self.calcular_variabilidade(dados_clima)
        
        componentes = {**frequencias, **variabilidade}
        
        indice = sum(self.pesos.get(k, 0) * v for k, v in componentes.items())
        indice = np.clip(indice, 0, 1)
        
        return {
            'indice_exposicao': round(indice, 4),
            'componentes': {k: round(v, 4) for k, v in componentes.items()},
            'classificacao': 'alta' if indice > 0.6 else ('moderada' if indice > 0.3 else 'baixa')
        }
    
    def mapa_exposicao(self, dados_estados: Dict) -> Dict:
        """Calcula exposição por estado."""
        resultado = {}
        
        for estado, dados in dados_estados.items():
            resultado[estado] = self.calcular_indice(dados)
        
        return resultado
