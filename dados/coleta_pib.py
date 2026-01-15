# -*- coding: utf-8 -*-
"""
Módulo de Coleta de Dados do PIB
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict


class ColetorPIB:
    """Coleta dados do PIB estadual e setorial."""
    
    # PIB base 2020 (bilhões R$)
    PIB_BASE = {
        'RS': {'total': 470, 'agro': 70, 'industria': 100, 'servicos': 280},
        'SC': {'total': 320, 'agro': 30, 'industria': 110, 'servicos': 165},
        'PR': {'total': 450, 'agro': 60, 'industria': 95, 'servicos': 270}
    }
    
    def __init__(self, ano_inicio: int = 2000, ano_fim: int = 2024):
        self.ano_inicio = ano_inicio
        self.ano_fim = ano_fim
        self.dados = {}
        np.random.seed(46)
    
    def gerar_serie_pib(self, estado: str) -> pd.DataFrame:
        """Gera série temporal anual do PIB."""
        anos = list(range(self.ano_inicio, self.ano_fim + 1))
        n = len(anos)
        pib_base = self.PIB_BASE[estado]
        
        dados = {'ano': anos}
        
        # Taxas de crescimento por setor
        taxas = {
            'total': np.random.normal(0.025, 0.02, n),
            'agro': np.random.normal(0.03, 0.08, n),  # Mais volátil
            'industria': np.random.normal(0.02, 0.03, n),
            'servicos': np.random.normal(0.028, 0.015, n)
        }
        
        # Crises econômicas (2008-2009, 2015-2016, 2020)
        for i, ano in enumerate(anos):
            if ano in [2009, 2015, 2016]:
                for setor in taxas:
                    taxas[setor][i] -= 0.03
            if ano == 2020:
                taxas['total'][i] -= 0.04
                taxas['servicos'][i] -= 0.06
        
        # Gerar séries
        for setor, base in pib_base.items():
            # Ajustar para 2000 (PIB era menor)
            fator_2000 = 0.4  # PIB 2000 ≈ 40% do PIB 2020
            pib = [base * fator_2000]
            
            for i in range(1, n):
                pib.append(pib[-1] * (1 + taxas[setor][i]))
            
            dados[f'pib_{setor}'] = np.round(pib, 3)
        
        # Participação do agro no PIB total
        df = pd.DataFrame(dados)
        df['participacao_agro'] = np.round(df['pib_agro'] / df['pib_total'] * 100, 2)
        df['estado'] = estado
        df.set_index('ano', inplace=True)
        return df
    
    def coletar_todos_estados(self) -> Dict[str, pd.DataFrame]:
        for estado in ['RS', 'SC', 'PR']:
            self.dados[estado] = self.gerar_serie_pib(estado)
        return self.dados
    
    def obter_serie_trimestral(self, estado: str) -> pd.DataFrame:
        """Desagrega PIB anual para trimestral."""
        if not self.dados:
            self.coletar_todos_estados()
        
        df = self.dados[estado]
        
        trimestres = []
        for ano in df.index:
            for q in range(1, 5):
                pib_total = df.loc[ano, 'pib_total'] / 4
                # Sazonalidade trimestral
                sazonal = [0.92, 1.02, 1.05, 1.01]
                pib_trim = pib_total * sazonal[q-1]
                trimestres.append({
                    'data': pd.Timestamp(f'{ano}-{q*3:02d}-01'),
                    'pib_trimestral': round(pib_trim, 3),
                    'trimestre': q
                })
        
        return pd.DataFrame(trimestres).set_index('data')
    
    def resumo_estatistico(self) -> pd.DataFrame:
        if not self.dados:
            self.coletar_todos_estados()
        
        resumo = []
        for estado, df in self.dados.items():
            resumo.append({
                'estado': estado,
                'pib_2024': df.loc[self.ano_fim, 'pib_total'] if self.ano_fim in df.index else df['pib_total'].iloc[-1],
                'crescimento_medio': (df['pib_total'].iloc[-1] / df['pib_total'].iloc[0]) ** (1/len(df)) - 1,
                'participacao_agro_media': df['participacao_agro'].mean()
            })
        return pd.DataFrame(resumo)
