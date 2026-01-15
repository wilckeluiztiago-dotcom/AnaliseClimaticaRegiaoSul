# -*- coding: utf-8 -*-
"""
Módulo VECM - Modelo de Correção de Erros Vetorial
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from statsmodels.tsa.vector_ar.vecm import VECM as VECMModel, coint_johansen
import warnings
warnings.filterwarnings('ignore')


class ModeloVECM:
    """Modelagem VECM para cointegração de longo prazo."""
    
    def __init__(self):
        self.modelo = None
        self.resultado = None
        self.rank_coint = None
    
    def teste_cointegracao(self, dados: pd.DataFrame, 
                           det_order: int = 0) -> Dict:
        """
        Teste de cointegração de Johansen.
        det_order: -1 (sem constante), 0 (constante restrita), 1 (constante irrestrita)
        """
        dados_limpos = dados.dropna()
        
        resultado = coint_johansen(dados_limpos, det_order, 1)
        
        # Estatísticas de traço
        trace_stat = resultado.lr1
        trace_crit = resultado.cvt[:, 1]  # 5% crítico
        
        # Estatísticas de autovalor máximo
        eigen_stat = resultado.lr2
        eigen_crit = resultado.cvm[:, 1]
        
        # Determinar rank de cointegração
        rank = 0
        for i in range(len(trace_stat)):
            if trace_stat[i] > trace_crit[i]:
                rank = i + 1
        
        self.rank_coint = rank
        
        return {
            'rank_cointegracao': rank,
            'estatistica_traco': [round(v, 4) for v in trace_stat],
            'valor_critico_traco': [round(v, 4) for v in trace_crit],
            'estatistica_autovalor': [round(v, 4) for v in eigen_stat],
            'valor_critico_autovalor': [round(v, 4) for v in eigen_crit],
            'cointegracao_detectada': rank > 0
        }
    
    def ajustar(self, dados: pd.DataFrame, 
                k_ar_diff: int = 1,
                coint_rank: int = None) -> Dict:
        """Ajusta modelo VECM."""
        dados_limpos = dados.dropna()
        
        if coint_rank is None:
            teste = self.teste_cointegracao(dados)
            coint_rank = teste['rank_cointegracao']
        
        if coint_rank == 0:
            raise ValueError("Nenhuma relação de cointegração detectada.")
        
        self.modelo = VECMModel(dados_limpos, k_ar_diff=k_ar_diff, coint_rank=coint_rank)
        self.resultado = self.modelo.fit()
        
        return {
            'rank_cointegracao': coint_rank,
            'lags_diferenca': k_ar_diff,
            'alpha': {
                nome: [round(v, 5) for v in self.resultado.alpha[i]]
                for i, nome in enumerate(dados.columns)
            },
            'beta': {
                nome: [round(v, 5) for v in self.resultado.beta[i]]
                for i, nome in enumerate(dados.columns)
            },
            'n_obs': len(dados_limpos)
        }
    
    def relacao_longo_prazo(self) -> Dict:
        """Extrai relações de equilíbrio de longo prazo."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        beta = self.resultado.beta
        
        return {
            'coeficientes_beta': [[round(v, 5) for v in linha] for linha in beta],
            'interpretacao': 'Relação de cointegração normalizada'
        }
    
    def velocidade_ajuste(self) -> Dict:
        """Retorna velocidades de ajuste (alpha)."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        alpha = self.resultado.alpha
        
        return {
            'coeficientes_alpha': [[round(v, 5) for v in linha] for linha in alpha],
            'interpretacao': 'Velocidade de ajuste ao equilíbrio'
        }
    
    def prever(self, passos: int = 12) -> pd.DataFrame:
        """Previsão com VECM."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        previsao = self.resultado.predict(steps=passos)
        
        return pd.DataFrame(
            previsao.round(5),
            columns=self.modelo.endog_names
        )
    
    def diagnostico(self) -> Dict:
        """Diagnóstico do VECM."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        residuos = self.resultado.resid
        
        from scipy import stats
        
        return {
            'media_residuos': [round(np.mean(residuos[:, i]), 5) for i in range(residuos.shape[1])],
            'desvio_residuos': [round(np.std(residuos[:, i]), 5) for i in range(residuos.shape[1])],
            'correlacao_residuos': [[round(v, 4) for v in linha] for linha in np.corrcoef(residuos.T)]
        }
