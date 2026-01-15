# -*- coding: utf-8 -*-
"""
Módulo de Capacidade Adaptativa
Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict
import warnings
warnings.filterwarnings('ignore')


class CapacidadeAdaptativa:
    """Cálculo do índice de capacidade adaptativa."""
    
    INDICADORES = {
        'RS': {
            'capital_humano': 0.72, 'capital_social': 0.68, 'capital_financeiro': 0.65,
            'capital_fisico': 0.70, 'capital_natural': 0.75, 'governanca': 0.62,
            'tecnologia': 0.58, 'conhecimento': 0.70, 'flexibilidade': 0.55
        },
        'SC': {
            'capital_humano': 0.78, 'capital_social': 0.72, 'capital_financeiro': 0.70,
            'capital_fisico': 0.75, 'capital_natural': 0.70, 'governanca': 0.68,
            'tecnologia': 0.65, 'conhecimento': 0.75, 'flexibilidade': 0.60
        },
        'PR': {
            'capital_humano': 0.70, 'capital_social': 0.65, 'capital_financeiro': 0.62,
            'capital_fisico': 0.68, 'capital_natural': 0.72, 'governanca': 0.60,
            'tecnologia': 0.55, 'conhecimento': 0.68, 'flexibilidade': 0.52
        }
    }
    
    def __init__(self):
        self.pesos = {
            'capital_humano': 0.15, 'capital_social': 0.12, 'capital_financeiro': 0.15,
            'capital_fisico': 0.12, 'capital_natural': 0.10, 'governanca': 0.12,
            'tecnologia': 0.10, 'conhecimento': 0.08, 'flexibilidade': 0.06
        }
    
    def calcular_indice(self, estado: str) -> Dict:
        """Calcula índice de capacidade adaptativa."""
        indicadores = self.INDICADORES.get(estado, {})
        
        indice = sum(self.pesos.get(k, 0) * v for k, v in indicadores.items())
        
        if indice > 0.7:
            classe = 'alta'
        elif indice > 0.5:
            classe = 'moderada'
        else:
            classe = 'baixa'
        
        return {
            'estado': estado,
            'indice_capacidade': round(indice, 4),
            'classificacao': classe,
            'indicadores': indicadores
        }
    
    def calcular_todos_estados(self) -> Dict:
        """Calcula para todos os estados."""
        return {estado: self.calcular_indice(estado) for estado in ['RS', 'SC', 'PR']}
    
    def identificar_lacunas(self, estado: str) -> Dict:
        """Identifica áreas que precisam de melhorias."""
        indicadores = self.INDICADORES.get(estado, {})
        
        lacunas = {k: round(1 - v, 3) for k, v in indicadores.items()}
        ranking = sorted(lacunas.items(), key=lambda x: x[1], reverse=True)
        
        return {
            'lacunas': lacunas,
            'prioridades': [k for k, v in ranking[:3]]
        }
    
    def cenario_melhoria(self, estado: str, investimento: str) -> Dict:
        """Simula cenário de melhoria."""
        indicadores = self.INDICADORES.get(estado, {}).copy()
        base = self.calcular_indice(estado)['indice_capacidade']
        
        melhorias = {
            'educacao': ['capital_humano', 'conhecimento'],
            'infraestrutura': ['capital_fisico', 'tecnologia'],
            'financeiro': ['capital_financeiro']
        }
        
        for ind in melhorias.get(investimento, []):
            if ind in indicadores:
                indicadores[ind] = min(1, indicadores[ind] + 0.1)
        
        novo_indice = sum(self.pesos.get(k, 0) * v for k, v in indicadores.items())
        
        return {
            'indice_atual': round(base, 4),
            'indice_projetado': round(novo_indice, 4),
            'ganho': round(novo_indice - base, 4)
        }
