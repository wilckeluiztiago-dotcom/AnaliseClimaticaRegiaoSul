# -*- coding: utf-8 -*-
"""
Módulo de Projeções Climáticas
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')


class ProjecoesClimaticas:
    """Projeções climáticas para horizontes futuros."""
    
    def __init__(self):
        self.anos_projecao = [2030, 2050, 2070, 2100]
    
    def projetar_serie(self, serie: pd.Series, cenario: str, 
                       horizonte: int = 2050) -> pd.Series:
        """Projeta série temporal para o futuro."""
        tendencias = {
            'RCP2.6': {'temp': 0.02, 'precip': 0.001},
            'RCP4.5': {'temp': 0.035, 'precip': 0.0},
            'RCP8.5': {'temp': 0.06, 'precip': -0.003}
        }
        
        tend = tendencias.get(cenario, tendencias['RCP4.5'])
        
        ultimo_ano = serie.index[-1].year if hasattr(serie.index, 'year') else 2024
        anos_futuros = horizonte - ultimo_ano
        
        # Projetar com tendência
        ultimo_valor = serie.iloc[-1]
        projecao = ultimo_valor * (1 + tend['temp'] * anos_futuros)
        
        datas_futuras = pd.date_range(
            start=f'{ultimo_ano + 1}-01-01',
            end=f'{horizonte}-12-31',
            freq='M'
        )
        
        n = len(datas_futuras)
        valores = np.linspace(ultimo_valor, projecao, n)
        valores += np.random.normal(0, serie.std() * 0.5, n)
        
        return pd.Series(valores.round(2), index=datas_futuras)
    
    def projecao_multiplos_cenarios(self, serie: pd.Series, 
                                    horizonte: int = 2050) -> Dict:
        """Projeta para múltiplos cenários."""
        resultado = {}
        
        for cenario in ['RCP2.6', 'RCP4.5', 'RCP8.5']:
            proj = self.projetar_serie(serie, cenario, horizonte)
            resultado[cenario] = {
                'valores': proj.to_dict(),
                'media': round(proj.mean(), 3),
                'min': round(proj.min(), 3),
                'max': round(proj.max(), 3)
            }
        
        return resultado
    
    def projecao_risco(self, estado: str, cenario: str = 'RCP4.5') -> Dict:
        """Projeta evolução do risco climático."""
        # Risco base
        risco_base = {'RS': 0.45, 'SC': 0.38, 'PR': 0.42}[estado]
        
        # Fatores de aumento por cenário
        fatores = {
            'RCP2.6': [1.0, 1.05, 1.08, 1.10],
            'RCP4.5': [1.0, 1.10, 1.20, 1.35],
            'RCP8.5': [1.0, 1.15, 1.40, 1.80]
        }
        
        projecao = {}
        for i, ano in enumerate(self.anos_projecao):
            risco = min(risco_base * fatores[cenario][i], 1.0)
            projecao[ano] = round(risco, 4)
        
        return {
            'estado': estado,
            'cenario': cenario,
            'risco_atual': risco_base,
            'projecoes': projecao
        }
    
    def projecao_impacto_economico(self, estado: str) -> Dict:
        """Projeta impacto econômico das mudanças climáticas."""
        pib_agro = {'RS': 70, 'SC': 30, 'PR': 60}[estado]  # bilhões R$
        
        impactos = {}
        for cenario in ['RCP2.6', 'RCP4.5', 'RCP8.5']:
            perdas = {
                'RCP2.6': [1, 2, 3, 5],
                'RCP4.5': [2, 5, 8, 12],
                'RCP8.5': [3, 8, 15, 25]
            }[cenario]
            
            impactos[cenario] = {
                ano: round(pib_agro * perdas[i] / 100, 2)
                for i, ano in enumerate(self.anos_projecao)
            }
        
        return {
            'estado': estado,
            'pib_agro_atual': pib_agro,
            'perdas_projetadas_bilhoes': impactos
        }
    
    def resumo_projecoes(self) -> Dict:
        """Resumo das projeções para todos os estados/cenários."""
        resumo = {}
        
        for estado in ['RS', 'SC', 'PR']:
            resumo[estado] = {}
            for cenario in ['RCP2.6', 'RCP4.5', 'RCP8.5']:
                risco = self.projecao_risco(estado, cenario)
                impacto = self.projecao_impacto_economico(estado)
                
                resumo[estado][cenario] = {
                    'risco_2050': risco['projecoes'][2050],
                    'risco_2100': risco['projecoes'][2100],
                    'perda_2050_bi': impacto['perdas_projetadas_bilhoes'][cenario][2050],
                    'perda_2100_bi': impacto['perdas_projetadas_bilhoes'][cenario][2100]
                }
        
        return resumo
