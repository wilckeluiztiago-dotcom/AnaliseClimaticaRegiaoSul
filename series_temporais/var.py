# -*- coding: utf-8 -*-
"""
Módulo VAR - Vetores Autoregressivos
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
from statsmodels.tsa.api import VAR as VARModel
from statsmodels.tsa.stattools import grangercausalitytests
import warnings
warnings.filterwarnings('ignore')


class ModeloVAR:
    """Modelagem VAR multivariada para interdependências clima-economia."""
    
    def __init__(self, max_lags: int = 12):
        self.max_lags = max_lags
        self.modelo = None
        self.resultado = None
        self.lags_otimo = None
    
    def ajustar(self, dados: pd.DataFrame, lags: int = None) -> Dict:
        """Ajusta modelo VAR."""
        dados_limpos = dados.dropna()
        self.modelo = VARModel(dados_limpos)
        
        if lags is None:
            selecao = self.modelo.select_order(maxlags=self.max_lags)
            lags = selecao.aic
        
        self.lags_otimo = lags
        self.resultado = self.modelo.fit(lags)
        
        return {
            'lags': lags,
            'aic': round(self.resultado.aic, 5),
            'bic': round(self.resultado.bic, 5),
            'hqic': round(self.resultado.hqic, 5),
            'fpe': round(self.resultado.fpe, 8),
            'variaveis': list(dados.columns),
            'n_obs': self.resultado.nobs
        }
    
    def funcao_impulso_resposta(self, periodos: int = 12) -> Dict:
        """Calcula funções de impulso-resposta."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        irf = self.resultado.irf(periodos)
        
        resultado = {}
        for i, var_origem in enumerate(self.resultado.names):
            for j, var_destino in enumerate(self.resultado.names):
                chave = f'{var_origem}_para_{var_destino}'
                resultado[chave] = [round(v, 6) for v in irf.irfs[:, j, i]]
        
        return resultado
    
    def decomposicao_variancia(self, periodos: int = 12) -> Dict:
        """Decomposição da variância do erro de previsão."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        fevd = self.resultado.fevd(periodos)
        
        resultado = {}
        for i, var in enumerate(self.resultado.names):
            resultado[var] = {
                self.resultado.names[j]: [round(v, 4) for v in fevd.decomp[:, i, j]]
                for j in range(len(self.resultado.names))
            }
        
        return resultado
    
    def teste_causalidade_granger(self, dados: pd.DataFrame, 
                                   maxlag: int = 4) -> Dict:
        """Testes de causalidade de Granger."""
        resultados = {}
        colunas = dados.columns.tolist()
        
        for i, col1 in enumerate(colunas):
            for j, col2 in enumerate(colunas):
                if i != j:
                    try:
                        teste = grangercausalitytests(
                            dados[[col1, col2]].dropna(), 
                            maxlag=maxlag,
                            verbose=False
                        )
                        p_valores = [round(teste[lag+1][0]['ssr_ftest'][1], 5) 
                                    for lag in range(maxlag)]
                        resultados[f'{col2}_causa_{col1}'] = {
                            'p_valores': p_valores,
                            'causalidade': min(p_valores) < 0.05
                        }
                    except:
                        pass
        
        return resultados
    
    def prever(self, passos: int = 12) -> pd.DataFrame:
        """Previsão multivariada."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        previsao = self.resultado.forecast(
            self.resultado.endog[-self.lags_otimo:], 
            steps=passos
        )
        
        return pd.DataFrame(
            previsao.round(5),
            columns=self.resultado.names
        )
    
    def diagnostico(self) -> Dict:
        """Diagnóstico do modelo VAR."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        return {
            'durbin_watson': {
                nome: round(val, 4) 
                for nome, val in zip(
                    self.resultado.names,
                    self.resultado.test_whiteness(nlags=10).durint
                ) if hasattr(self.resultado.test_whiteness(nlags=10), 'durint')
            } if hasattr(self.resultado, 'test_whiteness') else {},
            'r_quadrado': {
                nome: round(val, 4)
                for nome, val in zip(
                    self.resultado.names,
                    [eq.rsquared for eq in self.resultado.equations.values()]
                ) if hasattr(self.resultado, 'equations')
            } if hasattr(self.resultado, 'equations') else {}
        }
