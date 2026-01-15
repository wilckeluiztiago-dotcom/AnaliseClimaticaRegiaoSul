# -*- coding: utf-8 -*-
"""
Módulo de Preprocessamento de Dados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple
from scipy import stats


class Preprocessador:
    """Limpeza e preparação de dados."""
    
    def __init__(self):
        self.estatisticas_originais = {}
    
    def tratar_missing(self, df: pd.DataFrame, metodo: str = 'interpolacao') -> pd.DataFrame:
        """
        Trata valores faltantes.
        Métodos: 'interpolacao', 'media', 'forward_fill', 'drop'
        """
        df_limpo = df.copy()
        
        if metodo == 'interpolacao':
            df_limpo = df_limpo.interpolate(method='linear')
        elif metodo == 'media':
            df_limpo = df_limpo.fillna(df_limpo.mean())
        elif metodo == 'forward_fill':
            df_limpo = df_limpo.ffill().bfill()
        elif metodo == 'drop':
            df_limpo = df_limpo.dropna()
        
        return df_limpo
    
    def remover_outliers(self, df: pd.DataFrame, colunas: list = None,
                         metodo: str = 'iqr', limiar: float = 1.5) -> pd.DataFrame:
        """Remove outliers usando IQR ou Z-score."""
        df_limpo = df.copy()
        colunas = colunas or df.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in colunas:
            if metodo == 'iqr':
                Q1 = df_limpo[col].quantile(0.25)
                Q3 = df_limpo[col].quantile(0.75)
                IQR = Q3 - Q1
                mask = (df_limpo[col] >= Q1 - limiar * IQR) & (df_limpo[col] <= Q3 + limiar * IQR)
                df_limpo.loc[~mask, col] = np.nan
            elif metodo == 'zscore':
                z = np.abs(stats.zscore(df_limpo[col], nan_policy='omit'))
                df_limpo.loc[z > limiar, col] = np.nan
        
        return self.tratar_missing(df_limpo)
    
    def criar_lags(self, df: pd.DataFrame, colunas: list, lags: list) -> pd.DataFrame:
        """Cria variáveis defasadas."""
        df_lags = df.copy()
        for col in colunas:
            for lag in lags:
                df_lags[f'{col}_lag{lag}'] = df_lags[col].shift(lag)
        return df_lags
    
    def criar_diferencas(self, df: pd.DataFrame, colunas: list, ordem: int = 1) -> pd.DataFrame:
        """Cria séries diferenciadas."""
        df_diff = df.copy()
        for col in colunas:
            df_diff[f'{col}_diff{ordem}'] = df_diff[col].diff(ordem)
        return df_diff
    
    def criar_medias_moveis(self, df: pd.DataFrame, colunas: list, 
                            janelas: list) -> pd.DataFrame:
        """Cria médias móveis."""
        df_mm = df.copy()
        for col in colunas:
            for janela in janelas:
                df_mm[f'{col}_mm{janela}'] = df_mm[col].rolling(window=janela).mean()
        return df_mm
    
    def detectar_sazonalidade(self, serie: pd.Series, periodo: int = 12) -> Dict:
        """Detecta componentes sazonais."""
        n = len(serie)
        if n < 2 * periodo:
            return {'sazonal': False, 'forca': 0}
        
        # Análise de autocorrelação
        acf_vals = [serie.autocorr(lag=i) for i in range(1, periodo + 1)]
        forca = abs(acf_vals[periodo - 1]) if len(acf_vals) >= periodo else 0
        
        return {
            'sazonal': forca > 0.3,
            'forca': round(forca, 4),
            'periodo': periodo,
            'acf_valores': [round(v, 4) for v in acf_vals]
        }
    
    def resumo_qualidade(self, df: pd.DataFrame) -> Dict:
        """Gera relatório de qualidade dos dados."""
        return {
            'n_linhas': len(df),
            'n_colunas': len(df.columns),
            'missing_total': int(df.isna().sum().sum()),
            'missing_por_coluna': df.isna().sum().to_dict(),
            'tipos_dados': df.dtypes.astype(str).to_dict(),
            'duplicatas': int(df.duplicated().sum())
        }
