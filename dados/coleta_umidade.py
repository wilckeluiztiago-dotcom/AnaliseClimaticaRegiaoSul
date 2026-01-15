# -*- coding: utf-8 -*-
"""
Módulo de Coleta de Dados de Umidade
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict


class ColetorUmidade:
    """Coleta e gera dados de umidade relativa do ar."""
    
    PARAMETROS = {
        'RS': {'media': 75, 'amplitude': 12, 'desvio': 8},
        'SC': {'media': 80, 'amplitude': 10, 'desvio': 7},
        'PR': {'media': 72, 'amplitude': 15, 'desvio': 9}
    }
    
    def __init__(self, ano_inicio: int = 2000, ano_fim: int = 2024):
        self.ano_inicio = ano_inicio
        self.ano_fim = ano_fim
        self.dados = {}
        np.random.seed(44)
    
    def gerar_serie_umidade(self, estado: str) -> pd.DataFrame:
        """Gera série temporal de umidade mensal."""
        params = self.PARAMETROS[estado]
        
        datas = pd.date_range(f'{self.ano_inicio}-01-01', f'{self.ano_fim}-12-31', freq='M')
        n = len(datas)
        
        # Sazonalidade inversa à temperatura
        meses = datas.month
        sazonalidade = params['amplitude'] * np.cos(2 * np.pi * meses / 12)
        ruido = np.random.normal(0, params['desvio'], n)
        
        umidade = params['media'] + sazonalidade + ruido
        umidade = np.clip(umidade, 30, 100)
        
        df = pd.DataFrame({
            'data': datas,
            'estado': estado,
            'umidade_media': np.round(umidade, 2),
            'umidade_minima': np.round(np.clip(umidade - np.random.uniform(10, 20, n), 20, 95), 2),
            'umidade_maxima': np.round(np.clip(umidade + np.random.uniform(5, 15, n), 40, 100), 2)
        })
        df.set_index('data', inplace=True)
        return df
    
    def coletar_todos_estados(self) -> Dict[str, pd.DataFrame]:
        for estado in ['RS', 'SC', 'PR']:
            self.dados[estado] = self.gerar_serie_umidade(estado)
        return self.dados
    
    def resumo_estatistico(self) -> pd.DataFrame:
        if not self.dados:
            self.coletar_todos_estados()
        
        resumo = []
        for estado, df in self.dados.items():
            resumo.append({
                'estado': estado,
                'umidade_media': df['umidade_media'].mean(),
                'umidade_min': df['umidade_minima'].min(),
                'umidade_max': df['umidade_maxima'].max()
            })
        return pd.DataFrame(resumo)
