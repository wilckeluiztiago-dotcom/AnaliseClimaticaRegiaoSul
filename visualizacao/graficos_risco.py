# -*- coding: utf-8 -*-
"""
Módulo de Gráficos de Risco Climático
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')


class GraficosRisco:
    """Gráficos e mapas de risco climático."""
    
    def __init__(self, diretorio_saida: str = 'graficos'):
        self.diretorio = diretorio_saida
        self.cores_risco = {
            'baixo': '#4CAF50', 'moderado': '#FFEB3B',
            'alto': '#FF9800', 'muito_alto': '#F44336', 'extremo': '#9C27B0'
        }
        self.cores_estados = {'RS': '#1E88E5', 'SC': '#43A047', 'PR': '#FDD835'}
    
    def mapa_estados_sul(self, riscos: dict, titulo: str, arquivo: str = None) -> None:
        """Cria mapa esquemático dos estados do Sul com riscos."""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        # Coordenadas aproximadas dos estados
        estados = {
            'PR': {'x': 0.5, 'y': 0.75, 'w': 0.35, 'h': 0.2},
            'SC': {'x': 0.55, 'y': 0.48, 'w': 0.28, 'h': 0.18},
            'RS': {'x': 0.35, 'y': 0.15, 'w': 0.45, 'h': 0.28}
        }
        
        for estado, coords in estados.items():
            risco = riscos.get(estado, {})
            score = risco.get('score_risco', 0.5)
            
            if score < 0.25: cor = self.cores_risco['baixo']
            elif score < 0.40: cor = self.cores_risco['moderado']
            elif score < 0.55: cor = self.cores_risco['alto']
            elif score < 0.70: cor = self.cores_risco['muito_alto']
            else: cor = self.cores_risco['extremo']
            
            rect = mpatches.FancyBboxPatch(
                (coords['x'], coords['y']), coords['w'], coords['h'],
                boxstyle="round,pad=0.02", facecolor=cor, edgecolor='black',
                linewidth=2, alpha=0.8
            )
            ax.add_patch(rect)
            
            ax.text(coords['x'] + coords['w']/2, coords['y'] + coords['h']/2,
                   f"{estado}\n{score:.3f}", ha='center', va='center',
                   fontsize=14, fontweight='bold')
        
        # Legenda
        patches = [mpatches.Patch(color=c, label=l.replace('_', ' ').title()) 
                  for l, c in self.cores_risco.items()]
        ax.legend(handles=patches, loc='lower right', fontsize=10)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title(titulo, fontsize=16, fontweight='bold', pad=20)
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def grafico_spi(self, spi: pd.Series, arquivo: str = None) -> None:
        """Gráfico do SPI com classificação de seca."""
        fig, ax = plt.subplots(figsize=(14, 6))
        
        cores = np.where(spi >= 0, '#1E88E5', '#E53935')
        ax.bar(spi.index, spi.values, color=cores, width=25)
        
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.axhline(y=-1, color='orange', linestyle='--', alpha=0.5, label='Seca Moderada')
        ax.axhline(y=-1.5, color='red', linestyle='--', alpha=0.5, label='Seca Severa')
        ax.axhline(y=-2, color='purple', linestyle='--', alpha=0.5, label='Seca Extrema')
        
        ax.set_xlabel('Data')
        ax.set_ylabel('SPI')
        ax.set_title('Índice Padronizado de Precipitação (SPI)', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right')
        ax.set_ylim(-3, 3)
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def radar_vulnerabilidade(self, dados: dict, arquivo: str = None) -> None:
        """Gráfico radar de vulnerabilidade."""
        categorias = list(list(dados.values())[0].keys())
        n = len(categorias)
        angulos = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
        angulos += angulos[:1]
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
        
        for estado, valores in dados.items():
            vals = list(valores.values())
            vals += vals[:1]
            ax.plot(angulos, vals, 'o-', linewidth=2, label=estado, 
                   color=self.cores_estados.get(estado, 'gray'))
            ax.fill(angulos, vals, alpha=0.25, color=self.cores_estados.get(estado, 'gray'))
        
        ax.set_xticks(angulos[:-1])
        ax.set_xticklabels([c.replace('_', ' ').title() for c in categorias], size=10)
        ax.set_title('Índice de Vulnerabilidade por Estado', fontsize=14, fontweight='bold')
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1))
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def projecoes_cenarios(self, projecoes: dict, arquivo: str = None) -> None:
        """Gráfico de projeções climáticas por cenário."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        cores_cenario = {'RCP2.6': '#4CAF50', 'RCP4.5': '#FFC107', 'RCP8.5': '#F44336'}
        
        for cenario, dados in projecoes.items():
            anos = list(dados.keys())
            valores = list(dados.values())
            ax.plot(anos, valores, 'o-', linewidth=2, markersize=8,
                   label=cenario, color=cores_cenario.get(cenario, 'gray'))
        
        ax.set_xlabel('Ano')
        ax.set_ylabel('Índice de Risco')
        ax.set_title('Projeções de Risco Climático por Cenário', fontsize=14, fontweight='bold')
        ax.legend()
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
