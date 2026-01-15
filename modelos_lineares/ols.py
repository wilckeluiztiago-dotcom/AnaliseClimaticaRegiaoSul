# -*- coding: utf-8 -*-
"""
Módulo OLS - Mínimos Quadrados Ordinários
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import statsmodels.api as sm
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class ModeloOLS:
    """Regressão por Mínimos Quadrados Ordinários com diagnósticos completos."""
    
    def __init__(self):
        self.modelo = None
        self.resultado = None
        self.X = None
        self.y = None
    
    def ajustar(self, X: pd.DataFrame, y: pd.Series, adicionar_constante: bool = True) -> Dict:
        """Ajusta modelo OLS."""
        self.X = sm.add_constant(X) if adicionar_constante else X
        self.y = y
        
        self.modelo = sm.OLS(self.y, self.X)
        self.resultado = self.modelo.fit()
        
        return {
            'coeficientes': {k: round(v, 5) for k, v in self.resultado.params.items()},
            'erros_padrao': {k: round(v, 5) for k, v in self.resultado.bse.items()},
            't_estatistica': {k: round(v, 5) for k, v in self.resultado.tvalues.items()},
            'p_valores': {k: round(v, 5) for k, v in self.resultado.pvalues.items()},
            'r_quadrado': round(self.resultado.rsquared, 5),
            'r_quadrado_ajustado': round(self.resultado.rsquared_adj, 5),
            'f_estatistica': round(self.resultado.fvalue, 5),
            'f_p_valor': round(self.resultado.f_pvalue, 5),
            'aic': round(self.resultado.aic, 5),
            'bic': round(self.resultado.bic, 5),
            'durbin_watson': round(sm.stats.stattools.durbin_watson(self.resultado.resid), 5),
            'n_obs': int(self.resultado.nobs)
        }
    
    def prever(self, X_novo: pd.DataFrame = None, intervalo_confianca: bool = True,
              alpha: float = 0.05) -> pd.DataFrame:
        """Gera previsões com intervalos de confiança."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        if X_novo is None:
            X_pred = self.X
        else:
            X_pred = sm.add_constant(X_novo) if 'const' in self.X.columns else X_novo
        
        previsao = self.resultado.get_prediction(X_pred)
        
        if intervalo_confianca:
            sumario = previsao.summary_frame(alpha=alpha)
            return pd.DataFrame({
                'previsao': sumario['mean'].round(5),
                'limite_inferior': sumario['obs_ci_lower'].round(5),
                'limite_superior': sumario['obs_ci_upper'].round(5)
            })
        else:
            return pd.DataFrame({'previsao': previsao.predicted_mean.round(5)})
    
    def diagnosticos(self) -> Dict:
        """Diagnósticos completos do modelo."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        residuos = self.resultado.resid
        valores_ajustados = self.resultado.fittedvalues
        
        # Teste de normalidade
        jb_stat, jb_p = stats.jarque_bera(residuos)
        
        # Teste de heterocedasticidade (Breusch-Pagan)
        from statsmodels.stats.diagnostic import het_breuschpagan
        bp_stat, bp_p, _, _ = het_breuschpagan(residuos, self.X)
        
        # VIF para multicolinearidade
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        vif = {}
        for i, col in enumerate(self.X.columns):
            if col != 'const':
                vif[col] = round(variance_inflation_factor(self.X.values, i), 3)
        
        return {
            'normalidade': {
                'jarque_bera': round(jb_stat, 5),
                'p_valor': round(jb_p, 5),
                'normal': jb_p > 0.05
            },
            'heterocedasticidade': {
                'breusch_pagan': round(bp_stat, 5),
                'p_valor': round(bp_p, 5),
                'homocedastico': bp_p > 0.05
            },
            'multicolinearidade': {
                'vif': vif,
                'problematico': any(v > 10 for v in vif.values())
            },
            'residuos': {
                'media': round(np.mean(residuos), 8),
                'desvio_padrao': round(np.std(residuos), 5)
            }
        }
    
    def teste_hipotese_conjunta(self, restricoes: str) -> Dict:
        """Teste de hipótese conjunta (Wald)."""
        if self.resultado is None:
            raise ValueError("Modelo não ajustado.")
        
        wald = self.resultado.wald_test(restricoes)
        
        return {
            'estatistica': round(float(wald.statistic), 5),
            'p_valor': round(float(wald.pvalue), 5)
        }
    
    def resumo(self) -> str:
        """Retorna resumo do modelo."""
        if self.resultado is None:
            return "Modelo não ajustado."
        return str(self.resultado.summary())
