# -*- coding: utf-8 -*-
"""
Módulo de Coleta de Dados de Produção Agrícola
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict


class ColetorProducaoAgricola:
    """Coleta dados de produção agrícola do Sul do Brasil."""
    
    # Produção média por cultura e estado (mil toneladas/ano)
    PRODUCAO_BASE = {
        'RS': {'soja': 19000, 'milho': 5500, 'trigo': 2800, 'arroz': 7500, 'feijao': 80},
        'SC': {'soja': 2400, 'milho': 2800, 'trigo': 180, 'arroz': 1100, 'feijao': 150},
        'PR': {'soja': 20000, 'milho': 15000, 'trigo': 3500, 'arroz': 200, 'feijao': 600}
    }
    
    def __init__(self, ano_inicio: int = 2000, ano_fim: int = 2024):
        self.ano_inicio = ano_inicio
        self.ano_fim = ano_fim
        self.dados = {}
        np.random.seed(45)
    
    def gerar_serie_producao(self, estado: str) -> pd.DataFrame:
        """Gera série temporal anual de produção agrícola."""
        anos = list(range(self.ano_inicio, self.ano_fim + 1))
        n = len(anos)
        producao_base = self.PRODUCAO_BASE[estado]
        
        dados = {'ano': anos}
        
        for cultura, base in producao_base.items():
            # Tendência de crescimento
            tendencia = np.linspace(0.8, 1.2, n) * base
            # Variabilidade climática
            variabilidade = np.random.normal(0, 0.15 * base, n)
            # Choques (secas, inundações)
            choques = np.random.choice([0, -0.3 * base], n, p=[0.85, 0.15])
            
            producao = tendencia + variabilidade + choques
            producao = np.maximum(producao, base * 0.3)
            dados[f'{cultura}_producao'] = np.round(producao, 2)
            dados[f'{cultura}_area'] = np.round(producao / np.random.uniform(2.5, 3.5, n), 2)
            dados[f'{cultura}_produtividade'] = np.round(
                dados[f'{cultura}_producao'] / dados[f'{cultura}_area'], 3
            )
        
        df = pd.DataFrame(dados)
        df['estado'] = estado
        df.set_index('ano', inplace=True)
        return df
    
    def coletar_todos_estados(self) -> Dict[str, pd.DataFrame]:
        for estado in ['RS', 'SC', 'PR']:
            self.dados[estado] = self.gerar_serie_producao(estado)
        return self.dados
    
    def obter_serie_mensal(self, estado: str, cultura: str) -> pd.DataFrame:
        """Converte produção anual para mensal (distribuída no ciclo)."""
        if not self.dados:
            self.coletar_todos_estados()
        
        df_anual = self.dados[estado]
        
        # Criar série mensal
        datas = pd.date_range(f'{self.ano_inicio}-01-01', f'{self.ano_fim}-12-31', freq='M')
        mensal = pd.DataFrame({'data': datas})
        mensal['ano'] = mensal['data'].dt.year
        mensal['mes'] = mensal['data'].dt.month
        
        # Distribuir produção nos meses de colheita
        meses_colheita = {
            'soja': [2, 3, 4], 'milho': [2, 3, 7, 8], 
            'trigo': [9, 10, 11], 'arroz': [2, 3, 4], 'feijao': [11, 12, 5, 6]
        }
        
        producao_col = f'{cultura}_producao'
        mensal = mensal.merge(df_anual[[producao_col]].reset_index(), on='ano', how='left')
        
        mask = mensal['mes'].isin(meses_colheita.get(cultura, []))
        n_meses = len(meses_colheita.get(cultura, [1]))
        mensal['producao_mensal'] = np.where(mask, mensal[producao_col] / n_meses, 0)
        
        mensal.set_index('data', inplace=True)
        return mensal[['producao_mensal']]
    
    def resumo_estatistico(self) -> pd.DataFrame:
        if not self.dados:
            self.coletar_todos_estados()
        
        resumo = []
        for estado, df in self.dados.items():
            for cultura in ['soja', 'milho', 'trigo', 'arroz', 'feijao']:
                col = f'{cultura}_producao'
                resumo.append({
                    'estado': estado,
                    'cultura': cultura,
                    'producao_media': df[col].mean(),
                    'producao_total': df[col].sum(),
                    'producao_max': df[col].max(),
                    'producao_min': df[col].min()
                })
        return pd.DataFrame(resumo)
