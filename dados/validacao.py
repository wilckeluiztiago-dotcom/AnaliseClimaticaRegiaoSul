# -*- coding: utf-8 -*-
"""
Módulo de Validação de Dados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple


class Validador:
    """Validação de qualidade e consistência dos dados."""
    
    def __init__(self):
        self.relatorio = {}
    
    def validar_intervalo(self, df: pd.DataFrame, limites: Dict[str, Tuple]) -> Dict:
        """Valida se valores estão dentro de intervalos esperados."""
        resultado = {}
        
        for col, (minimo, maximo) in limites.items():
            if col in df.columns:
                fora = ((df[col] < minimo) | (df[col] > maximo)).sum()
                resultado[col] = {
                    'fora_intervalo': int(fora),
                    'pct_invalido': round(fora / len(df) * 100, 2),
                    'intervalo': (minimo, maximo)
                }
        
        return resultado
    
    def validar_completude(self, df: pd.DataFrame, limiar: float = 0.95) -> Dict:
        """Valida completude dos dados."""
        resultado = {}
        
        for col in df.columns:
            completude = 1 - df[col].isna().sum() / len(df)
            resultado[col] = {
                'completude': round(completude, 4),
                'aprovado': completude >= limiar
            }
        
        return resultado
    
    def validar_consistencia_temporal(self, df: pd.DataFrame, 
                                      coluna: str,
                                      variacao_max: float = 0.5) -> Dict:
        """Valida consistência temporal (variações abruptas)."""
        serie = df[coluna]
        variacao = serie.pct_change().abs()
        
        inconsistencias = (variacao > variacao_max).sum()
        
        return {
            'coluna': coluna,
            'inconsistencias': int(inconsistencias),
            'variacao_media': round(variacao.mean(), 4),
            'variacao_max': round(variacao.max(), 4)
        }
    
    def validar_correlacao_esperada(self, df: pd.DataFrame,
                                    pares: List[Tuple[str, str, str]]) -> Dict:
        """Valida correlações esperadas entre variáveis."""
        resultado = {}
        
        for col1, col2, direcao in pares:
            if col1 in df.columns and col2 in df.columns:
                corr = df[col1].corr(df[col2])
                esperado = (direcao == 'positiva' and corr > 0) or \
                          (direcao == 'negativa' and corr < 0)
                
                resultado[f'{col1}_vs_{col2}'] = {
                    'correlacao': round(corr, 4),
                    'direcao_esperada': direcao,
                    'aprovado': esperado
                }
        
        return resultado
    
    def validar_estacionariedade(self, serie: pd.Series) -> Dict:
        """Valida estacionariedade usando teste ADF simplificado."""
        from scipy import stats
        
        # Teste simplificado de tendência
        n = len(serie)
        x = np.arange(n)
        slope, _, r_value, p_value, _ = stats.linregress(x, serie.values)
        
        return {
            'tendencia': 'presente' if p_value < 0.05 else 'ausente',
            'inclinacao': round(slope, 6),
            'r_quadrado': round(r_value**2, 4),
            'p_valor': round(p_value, 4)
        }
    
    def gerar_relatorio_qualidade(self, df: pd.DataFrame) -> Dict:
        """Gera relatório completo de qualidade."""
        self.relatorio = {
            'dimensoes': {
                'linhas': len(df),
                'colunas': len(df.columns)
            },
            'missing': {
                col: int(df[col].isna().sum()) for col in df.columns
            },
            'tipos': {
                col: str(df[col].dtype) for col in df.columns
            },
            'estatisticas': df.describe().to_dict()
        }
        
        return self.relatorio
    
    def score_qualidade(self, df: pd.DataFrame) -> float:
        """Calcula score de qualidade geral (0-100)."""
        # Completude (40%)
        completude = 1 - df.isna().sum().sum() / (len(df) * len(df.columns))
        
        # Consistência (30%) - sem duplicatas
        duplicatas = df.duplicated().sum() / len(df)
        
        # Cobertura temporal (30%)
        if isinstance(df.index, pd.DatetimeIndex):
            dias_esperados = (df.index.max() - df.index.min()).days
            cobertura = len(df) / max(dias_esperados / 30, 1)
        else:
            cobertura = 1
        
        score = (completude * 40 + (1 - duplicatas) * 30 + min(cobertura, 1) * 30)
        
        return round(score, 2)
