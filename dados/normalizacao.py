# -*- coding: utf-8 -*-
"""
Módulo de Normalização de Dados
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler


class Normalizador:
    """Normalização e padronização de dados."""
    
    def __init__(self):
        self.scalers = {}
        self.parametros = {}
    
    def padronizar(self, df: pd.DataFrame, colunas: list = None) -> Tuple[pd.DataFrame, Dict]:
        """Padronização Z-score (média 0, desvio 1)."""
        df_norm = df.copy()
        colunas = colunas or df.select_dtypes(include=[np.number]).columns.tolist()
        
        params = {}
        for col in colunas:
            media = df_norm[col].mean()
            desvio = df_norm[col].std()
            df_norm[col] = (df_norm[col] - media) / desvio
            params[col] = {'media': media, 'desvio': desvio}
        
        self.parametros['padronizacao'] = params
        return df_norm, params
    
    def normalizar_minmax(self, df: pd.DataFrame, colunas: list = None,
                          intervalo: Tuple[float, float] = (0, 1)) -> Tuple[pd.DataFrame, Dict]:
        """Normalização Min-Max."""
        df_norm = df.copy()
        colunas = colunas or df.select_dtypes(include=[np.number]).columns.tolist()
        
        params = {}
        for col in colunas:
            minimo = df_norm[col].min()
            maximo = df_norm[col].max()
            df_norm[col] = (df_norm[col] - minimo) / (maximo - minimo)
            df_norm[col] = df_norm[col] * (intervalo[1] - intervalo[0]) + intervalo[0]
            params[col] = {'min': minimo, 'max': maximo}
        
        self.parametros['minmax'] = params
        return df_norm, params
    
    def normalizar_robusta(self, df: pd.DataFrame, colunas: list = None) -> Tuple[pd.DataFrame, Dict]:
        """Normalização robusta usando mediana e IQR."""
        df_norm = df.copy()
        colunas = colunas or df.select_dtypes(include=[np.number]).columns.tolist()
        
        params = {}
        for col in colunas:
            mediana = df_norm[col].median()
            q1 = df_norm[col].quantile(0.25)
            q3 = df_norm[col].quantile(0.75)
            iqr = q3 - q1
            df_norm[col] = (df_norm[col] - mediana) / iqr if iqr > 0 else 0
            params[col] = {'mediana': mediana, 'q1': q1, 'q3': q3, 'iqr': iqr}
        
        self.parametros['robusta'] = params
        return df_norm, params
    
    def transformar_log(self, df: pd.DataFrame, colunas: list) -> pd.DataFrame:
        """Transformação logarítmica."""
        df_log = df.copy()
        for col in colunas:
            df_log[f'{col}_log'] = np.log1p(df_log[col].clip(lower=0))
        return df_log
    
    def transformar_boxcox(self, df: pd.DataFrame, colunas: list) -> Tuple[pd.DataFrame, Dict]:
        """Transformação Box-Cox."""
        from scipy import stats
        
        df_bc = df.copy()
        lambdas = {}
        
        for col in colunas:
            dados = df_bc[col].dropna()
            if (dados > 0).all():
                dados_bc, lmbda = stats.boxcox(dados)
                df_bc[f'{col}_boxcox'] = np.nan
                df_bc.loc[df_bc[col].notna(), f'{col}_boxcox'] = dados_bc
                lambdas[col] = lmbda
        
        return df_bc, lambdas
    
    def inverter_padronizacao(self, df: pd.DataFrame, colunas: list = None) -> pd.DataFrame:
        """Inverte a padronização Z-score."""
        df_inv = df.copy()
        params = self.parametros.get('padronizacao', {})
        colunas = colunas or list(params.keys())
        
        for col in colunas:
            if col in params:
                df_inv[col] = df_inv[col] * params[col]['desvio'] + params[col]['media']
        
        return df_inv
    
    def inverter_minmax(self, df: pd.DataFrame, colunas: list = None) -> pd.DataFrame:
        """Inverte a normalização Min-Max."""
        df_inv = df.copy()
        params = self.parametros.get('minmax', {})
        colunas = colunas or list(params.keys())
        
        for col in colunas:
            if col in params:
                df_inv[col] = df_inv[col] * (params[col]['max'] - params[col]['min']) + params[col]['min']
        
        return df_inv
