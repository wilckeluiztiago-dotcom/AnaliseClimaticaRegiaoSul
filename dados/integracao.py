# -*- coding: utf-8 -*-
"""
Módulo de Integração de Dados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class Integrador:
    """Integração de múltiplas fontes de dados."""
    
    def __init__(self):
        self.dados_integrados = None
        self.metadados = {}
    
    def integrar_por_data(self, dfs: Dict[str, pd.DataFrame], 
                          coluna_data: str = None) -> pd.DataFrame:
        """Integra DataFrames por índice de data."""
        if not dfs:
            return pd.DataFrame()
        
        resultado = None
        for nome, df in dfs.items():
            df_temp = df.copy()
            
            # Adicionar prefixo às colunas
            df_temp.columns = [f'{nome}_{col}' if col not in ['data', 'estado'] 
                              else col for col in df_temp.columns]
            
            if resultado is None:
                resultado = df_temp
            else:
                resultado = resultado.join(df_temp, how='outer', rsuffix=f'_{nome}')
        
        return resultado
    
    def integrar_climatico_economico(self, dados_clima: Dict[str, pd.DataFrame],
                                     dados_economia: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Integra dados climáticos com econômicos."""
        dfs = []
        
        for estado in ['RS', 'SC', 'PR']:
            df_estado = pd.DataFrame()
            
            # Clima
            for tipo, dados in dados_clima.items():
                if estado in dados:
                    df_temp = dados[estado].copy()
                    for col in df_temp.columns:
                        if col not in ['estado']:
                            df_estado[f'{tipo}_{col}'] = df_temp[col]
            
            # Economia
            for tipo, dados in dados_economia.items():
                if estado in dados:
                    df_temp = dados[estado].copy()
                    for col in df_temp.columns:
                        if col not in ['estado']:
                            df_estado[f'{tipo}_{col}'] = df_temp[col]
            
            df_estado['estado'] = estado
            dfs.append(df_estado)
        
        return pd.concat(dfs, axis=0)
    
    def alinhar_frequencias(self, df_mensal: pd.DataFrame, 
                           df_anual: pd.DataFrame,
                           metodo: str = 'forward_fill') -> pd.DataFrame:
        """Alinha dados de diferentes frequências."""
        df_resultado = df_mensal.copy()
        
        # Criar coluna de ano para merge
        if isinstance(df_mensal.index, pd.DatetimeIndex):
            df_resultado['ano'] = df_mensal.index.year
        
        # Merge com dados anuais
        df_resultado = df_resultado.merge(
            df_anual.reset_index(),
            on='ano',
            how='left'
        )
        
        if metodo == 'forward_fill':
            df_resultado = df_resultado.ffill()
        elif metodo == 'interpolacao':
            df_resultado = df_resultado.interpolate()
        
        return df_resultado
    
    def criar_painel(self, dfs: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Cria estrutura de dados em painel."""
        paineis = []
        
        for estado, df in dfs.items():
            df_temp = df.copy()
            df_temp['estado'] = estado
            df_temp['periodo'] = range(len(df_temp))
            paineis.append(df_temp)
        
        painel = pd.concat(paineis, axis=0)
        painel = painel.set_index(['estado', 'periodo'])
        
        return painel
    
    def exportar_integrado(self, caminho: str) -> None:
        """Exporta dados integrados."""
        if self.dados_integrados is not None:
            self.dados_integrados.to_csv(caminho)
    
    def resumo_integracao(self) -> Dict:
        """Resumo dos dados integrados."""
        if self.dados_integrados is None:
            return {}
        
        return {
            'n_observacoes': len(self.dados_integrados),
            'n_variaveis': len(self.dados_integrados.columns),
            'periodo_inicio': str(self.dados_integrados.index.min()),
            'periodo_fim': str(self.dados_integrados.index.max()),
            'variaveis': list(self.dados_integrados.columns)
        }
