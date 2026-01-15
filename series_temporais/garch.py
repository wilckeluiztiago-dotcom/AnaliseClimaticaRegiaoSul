# -*- coding: utf-8 -*-
"""
Módulo GARCH - Volatilidade Condicional Heterocedástica
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
from arch import arch_model
import warnings
warnings.filterwarnings('ignore')


class ModeloGARCH:
    """Modelagem GARCH(p,q) para volatilidade condicional."""
    
    def __init__(self, p: int = 1, q: int = 1):
        self.p = p
        self.q = q
        self.modelo = None
        self.resultado = None
    
    def ajustar(self, retornos: pd.Series, dist: str = 'normal') -> Dict:
        """
        Ajusta modelo GARCH.
        dist: 'normal', 't', 'skewt' (distribuição dos erros)
        """
        retornos_limpos = retornos.dropna() * 100  # Escala percentual
        
        self.modelo = arch_model(
            retornos_limpos,
            mean='Constant',
            vol='GARCH',
            p=self.p,
            q=self.q,
            dist=dist
        )
        self.resultado = self.modelo.fit(disp='off')
        
        return {
            'omega': round(self.resultado.params['omega'], 8),
            'alpha': round(self.resultado.params[f'alpha[1]'], 5),
            'beta': round(self.resultado.params[f'beta[1]'], 5),
            'persistencia': round(
                self.resultado.params[f'alpha[1]'] + self.resultado.params[f'beta[1]'], 5
            ),
            'variancia_longo_prazo': round(
                self.resultado.params['omega'] / 
                (1 - self.resultado.params[f'alpha[1]'] - self.resultado.params[f'beta[1]']), 5
            ) if self.resultado.params[f'alpha[1]'] + self.resultado.params[f'beta[1]'] < 1 else np.inf,
            'aic': round(self.resultado.aic, 5),
            'bic': round(self.resultado.bic, 5),
            'log_likelihood': round(self.resultado.loglikelihood, 5)
        }
    
    def volatilidade_condicional(self) -> pd.Series:
        """Retorna a série de volatilidade condicional."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        return self.resultado.conditional_volatility / 100
    
    def prever_volatilidade(self, passos: int = 12) -> pd.DataFrame:
        """Previsão da volatilidade."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        previsao = self.resultado.forecast(horizon=passos)
        variancia = previsao.variance.iloc[-1]
        volatilidade = np.sqrt(variancia) / 100
        
        return pd.DataFrame({
            'volatilidade_prevista': volatilidade.round(5)
        })
    
    def valor_em_risco(self, retornos: pd.Series, 
                       confianca: float = 0.95) -> Dict:
        """Calcula Value at Risk (VaR)."""
        if self.resultado is None:
            self.ajustar(retornos)
        
        vol = self.volatilidade_condicional()
        z = -1.645 if confianca == 0.95 else -2.326  # Normal
        
        var = retornos.mean() + z * vol
        
        return {
            'var_95': round(var.iloc[-1], 5),
            'var_medio': round(var.mean(), 5),
            'volatilidade_atual': round(vol.iloc[-1], 5),
            'volatilidade_media': round(vol.mean(), 5)
        }
    
    def teste_efeitos_arch(self, retornos: pd.Series, lags: int = 5) -> Dict:
        """Teste de efeitos ARCH (Engle)."""
        from statsmodels.stats.diagnostic import het_arch
        
        retornos_limpos = retornos.dropna()
        stat, p_valor, _, _ = het_arch(retornos_limpos, nlags=lags)
        
        return {
            'estatistica': round(stat, 5),
            'p_valor': round(p_valor, 5),
            'efeitos_arch': p_valor < 0.05
        }
    
    def diagnostico(self) -> Dict:
        """Diagnóstico do modelo."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        resid_padrao = self.resultado.std_resid
        
        from scipy import stats
        
        return {
            'media_resid_padrao': round(np.mean(resid_padrao), 5),
            'variancia_resid_padrao': round(np.var(resid_padrao), 5),
            'assimetria': round(stats.skew(resid_padrao), 5),
            'curtose_excesso': round(stats.kurtosis(resid_padrao), 5),
            'jarque_bera': round(stats.jarque_bera(resid_padrao)[0], 5)
        }
