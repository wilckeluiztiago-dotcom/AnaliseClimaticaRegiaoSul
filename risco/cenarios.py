# -*- coding: utf-8 -*-
"""
Módulo de Cenários Climáticos
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class CenariosClimaticos:
    """Cenários climáticos RCP/SSP do IPCC."""
    
    CENARIOS = {
        'RCP2.6': {
            'nome': 'Sustentabilidade (RCP 2.6 / SSP1)',
            'descricao': 'Forte mitigação, aquecimento limitado a 2°C',
            'aumento_temp_2050': 1.0, 'aumento_temp_2100': 1.5,
            'var_precip_2050': 0.03, 'var_precip_2100': 0.05,
            'eventos_extremos': 1.2
        },
        'RCP4.5': {
            'nome': 'Intermediário (RCP 4.5 / SSP2)',
            'descricao': 'Mitigação moderada',
            'aumento_temp_2050': 1.5, 'aumento_temp_2100': 2.5,
            'var_precip_2050': 0.02, 'var_precip_2100': 0.00,
            'eventos_extremos': 1.5
        },
        'RCP8.5': {
            'nome': 'Pessimista (RCP 8.5 / SSP5)',
            'descricao': 'Sem mitigação, alto crescimento emisões',
            'aumento_temp_2050': 2.0, 'aumento_temp_2100': 4.5,
            'var_precip_2050': -0.05, 'var_precip_2100': -0.10,
            'eventos_extremos': 2.0
        }
    }
    
    def __init__(self):
        self.cenario_atual = None
    
    def obter_cenario(self, nome: str) -> Dict:
        """Retorna parâmetros de um cenário."""
        return self.CENARIOS.get(nome, self.CENARIOS['RCP4.5'])
    
    def projetar_temperatura(self, temp_base: float, cenario: str, ano: int) -> Dict:
        """Projeta temperatura futura."""
        params = self.obter_cenario(cenario)
        
        if ano <= 2024:
            delta = 0
        elif ano <= 2050:
            delta = params['aumento_temp_2050'] * (ano - 2024) / 26
        elif ano <= 2100:
            delta = params['aumento_temp_2050'] + \
                   (params['aumento_temp_2100'] - params['aumento_temp_2050']) * (ano - 2050) / 50
        else:
            delta = params['aumento_temp_2100']
        
        return {
            'cenario': cenario,
            'ano': ano,
            'temperatura_base': round(temp_base, 2),
            'aumento': round(delta, 2),
            'temperatura_projetada': round(temp_base + delta, 2)
        }
    
    def projetar_precipitacao(self, precip_base: float, cenario: str, ano: int) -> Dict:
        """Projeta precipitação futura."""
        params = self.obter_cenario(cenario)
        
        if ano <= 2024:
            var = 0
        elif ano <= 2050:
            var = params['var_precip_2050'] * (ano - 2024) / 26
        else:
            var = params['var_precip_2050'] + \
                 (params['var_precip_2100'] - params['var_precip_2050']) * (ano - 2050) / 50
        
        return {
            'cenario': cenario,
            'ano': ano,
            'precipitacao_base': round(precip_base, 2),
            'variacao_pct': round(var * 100, 2),
            'precipitacao_projetada': round(precip_base * (1 + var), 2)
        }
    
    def comparar_cenarios(self, ano: int = 2050) -> Dict:
        """Compara todos os cenários para um ano."""
        resultado = {}
        
        for nome in self.CENARIOS.keys():
            temp = self.projetar_temperatura(19.0, nome, ano)
            precip = self.projetar_precipitacao(1500, nome, ano)
            
            resultado[nome] = {
                'temperatura': temp['temperatura_projetada'],
                'aumento_temp': temp['aumento'],
                'precipitacao': precip['precipitacao_projetada'],
                'var_precip_pct': precip['variacao_pct']
            }
        
        return resultado
    
    def impacto_agricola(self, cenario: str, cultura: str, ano: int) -> Dict:
        """Estima impacto na produção agrícola."""
        params = self.obter_cenario(cenario)
        
        sensibilidade = {
            'soja': {'temp': -0.05, 'precip': 0.03},
            'milho': {'temp': -0.04, 'precip': 0.025},
            'trigo': {'temp': -0.08, 'precip': 0.02}
        }
        
        sens = sensibilidade.get(cultura, {'temp': -0.05, 'precip': 0.02})
        
        if ano <= 2024:
            impacto = 0
        elif ano <= 2050:
            delta_t = params['aumento_temp_2050'] * (ano - 2024) / 26
            delta_p = params['var_precip_2050'] * (ano - 2024) / 26
        else:
            delta_t = params['aumento_temp_2100']
            delta_p = params['var_precip_2100']
        
        impacto = sens['temp'] * delta_t + sens['precip'] * delta_p
        
        return {
            'cenario': cenario,
            'cultura': cultura,
            'ano': ano,
            'impacto_producao_pct': round(impacto * 100, 2)
        }
