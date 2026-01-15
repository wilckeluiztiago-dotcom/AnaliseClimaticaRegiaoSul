# -*- coding: utf-8 -*-
"""
Módulo de Coleta de Preços de Commodities
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict


class ColetorPrecoCommodities:
    """Coleta dados de preços de commodities agrícolas."""
    
    # Preços base (R$/saca ou R$/tonelada)
    PRECOS_BASE = {
        'soja': {'preco': 140, 'unidade': 'R$/saca 60kg', 'volatilidade': 0.15},
        'milho': {'preco': 65, 'unidade': 'R$/saca 60kg', 'volatilidade': 0.12},
        'trigo': {'preco': 70, 'unidade': 'R$/saca 60kg', 'volatilidade': 0.10},
        'arroz': {'preco': 90, 'unidade': 'R$/saca 50kg', 'volatilidade': 0.08},
        'feijao': {'preco': 250, 'unidade': 'R$/saca 60kg', 'volatilidade': 0.20}
    }
    
    def __init__(self, ano_inicio: int = 2000, ano_fim: int = 2024):
        self.ano_inicio = ano_inicio
        self.ano_fim = ano_fim
        self.dados = {}
        np.random.seed(47)
    
    def gerar_serie_precos(self, commodity: str) -> pd.DataFrame:
        """Gera série temporal mensal de preços."""
        params = self.PRECOS_BASE[commodity]
        
        datas = pd.date_range(f'{self.ano_inicio}-01-01', f'{self.ano_fim}-12-31', freq='M')
        n = len(datas)
        
        # Preço inicial (2000)
        preco_inicial = params['preco'] * 0.35
        
        # Tendência de alta (inflação + demanda global)
        tendencia = np.linspace(preco_inicial, params['preco'] * 1.1, n)
        
        # Sazonalidade
        meses = datas.month
        sazonalidade = {
            'soja': np.sin(2 * np.pi * (meses - 3) / 12) * params['preco'] * 0.05,
            'milho': np.sin(2 * np.pi * (meses - 2) / 12) * params['preco'] * 0.06,
            'trigo': np.sin(2 * np.pi * (meses - 9) / 12) * params['preco'] * 0.04,
            'arroz': np.sin(2 * np.pi * (meses - 3) / 12) * params['preco'] * 0.03,
            'feijao': np.sin(2 * np.pi * (meses - 6) / 12) * params['preco'] * 0.10
        }
        
        # GARCH-like volatility
        retornos = np.random.normal(0, params['volatilidade'] / np.sqrt(12), n)
        volatilidade = np.zeros(n)
        volatilidade[0] = params['volatilidade']
        for t in range(1, n):
            volatilidade[t] = 0.1 + 0.85 * volatilidade[t-1] + 0.10 * abs(retornos[t-1])
        
        ruido = retornos * tendencia
        
        preco = tendencia + sazonalidade[commodity] + ruido
        preco = np.maximum(preco, preco_inicial * 0.5)
        
        # Retorno mensal
        retorno_mensal = np.zeros(n)
        retorno_mensal[1:] = (preco[1:] - preco[:-1]) / preco[:-1] * 100
        
        df = pd.DataFrame({
            'data': datas,
            'commodity': commodity,
            'preco': np.round(preco, 2),
            'retorno_pct': np.round(retorno_mensal, 3),
            'volatilidade': np.round(volatilidade, 4)
        })
        df.set_index('data', inplace=True)
        return df
    
    def coletar_todas_commodities(self) -> Dict[str, pd.DataFrame]:
        for commodity in self.PRECOS_BASE.keys():
            self.dados[commodity] = self.gerar_serie_precos(commodity)
        return self.dados
    
    def obter_matriz_correlacao(self) -> pd.DataFrame:
        """Calcula matriz de correlação entre commodities."""
        if not self.dados:
            self.coletar_todas_commodities()
        
        precos = pd.DataFrame({
            commodity: df['retorno_pct'] 
            for commodity, df in self.dados.items()
        })
        return precos.corr()
    
    def calcular_volatilidade_historica(self, janela: int = 12) -> Dict[str, pd.DataFrame]:
        """Calcula volatilidade histórica rolling."""
        if not self.dados:
            self.coletar_todas_commodities()
        
        volatilidades = {}
        for commodity, df in self.dados.items():
            vol = df['retorno_pct'].rolling(window=janela).std() * np.sqrt(12)
            df_vol = df.copy()
            df_vol['volatilidade_hist'] = np.round(vol, 4)
            volatilidades[commodity] = df_vol
        
        return volatilidades
    
    def resumo_estatistico(self) -> pd.DataFrame:
        if not self.dados:
            self.coletar_todas_commodities()
        
        resumo = []
        for commodity, df in self.dados.items():
            resumo.append({
                'commodity': commodity,
                'preco_medio': df['preco'].mean(),
                'preco_atual': df['preco'].iloc[-1],
                'preco_min': df['preco'].min(),
                'preco_max': df['preco'].max(),
                'volatilidade_media': df['volatilidade'].mean(),
                'retorno_acumulado': (df['preco'].iloc[-1] / df['preco'].iloc[0] - 1) * 100
            })
        return pd.DataFrame(resumo)
