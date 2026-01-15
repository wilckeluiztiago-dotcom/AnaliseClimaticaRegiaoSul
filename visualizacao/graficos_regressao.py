# -*- coding: utf-8 -*-
"""
Módulo de Gráficos de Regressão
Autor: Luiz Tiago Wilcke
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-whitegrid')


class GraficosRegressao:
    """Gráficos de diagnóstico de regressão."""
    
    def __init__(self, diretorio_saida: str = 'graficos'):
        self.diretorio = diretorio_saida
    
    def diagnostico_completo(self, y_obs: np.ndarray, y_pred: np.ndarray,
                             residuos: np.ndarray, arquivo: str = None) -> None:
        """Gráficos de diagnóstico de regressão (4 painéis)."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. Resíduos vs Valores Ajustados
        axes[0, 0].scatter(y_pred, residuos, alpha=0.5, color='#1E88E5')
        axes[0, 0].axhline(y=0, color='red', linestyle='--')
        axes[0, 0].set_xlabel('Valores Ajustados')
        axes[0, 0].set_ylabel('Resíduos')
        axes[0, 0].set_title('Resíduos vs Ajustados')
        
        # Linha de tendência suavizada
        z = np.polyfit(y_pred, residuos, 2)
        p = np.poly1d(z)
        x_line = np.linspace(y_pred.min(), y_pred.max(), 100)
        axes[0, 0].plot(x_line, p(x_line), 'r-', alpha=0.8)
        
        # 2. Q-Q Plot
        stats.probplot(residuos, dist="norm", plot=axes[0, 1])
        axes[0, 1].set_title('Q-Q Plot (Normalidade)')
        
        # 3. Scale-Location (raiz dos resíduos padronizados)
        residuos_padrao = residuos / np.std(residuos)
        sqrt_residuos = np.sqrt(np.abs(residuos_padrao))
        axes[1, 0].scatter(y_pred, sqrt_residuos, alpha=0.5, color='#43A047')
        axes[1, 0].set_xlabel('Valores Ajustados')
        axes[1, 0].set_ylabel('√|Resíduos Padronizados|')
        axes[1, 0].set_title('Scale-Location')
        
        # 4. Histograma dos resíduos
        axes[1, 1].hist(residuos, bins=30, color='#FDD835', edgecolor='black', alpha=0.7)
        
        # Curva normal
        mu, std = stats.norm.fit(residuos)
        x = np.linspace(residuos.min(), residuos.max(), 100)
        p = stats.norm.pdf(x, mu, std) * len(residuos) * (residuos.max() - residuos.min()) / 30
        axes[1, 1].plot(x, p, 'r-', linewidth=2)
        axes[1, 1].set_xlabel('Resíduos')
        axes[1, 1].set_ylabel('Frequência')
        axes[1, 1].set_title('Distribuição dos Resíduos')
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def coeficientes_ridge(self, alphas: list, coeficientes: dict,
                           arquivo: str = None) -> None:
        """Trajetória dos coeficientes Ridge."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for var, coefs in coeficientes.items():
            ax.plot(alphas, coefs, label=var, linewidth=2)
        
        ax.set_xscale('log')
        ax.set_xlabel('Alpha (λ)')
        ax.set_ylabel('Coeficiente')
        ax.set_title('Trajetória dos Coeficientes (Ridge)', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def coeficientes_lasso(self, alphas: list, coeficientes: dict,
                           arquivo: str = None) -> None:
        """Trajetória dos coeficientes LASSO."""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for var, coefs in coeficientes.items():
            ax.plot(alphas, coefs, label=var, linewidth=2)
        
        ax.set_xscale('log')
        ax.set_xlabel('Alpha (λ)')
        ax.set_ylabel('Coeficiente')
        ax.set_title('Trajetória dos Coeficientes (LASSO)', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.axhline(y=0, color='black', linestyle='--', alpha=0.3)
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def matriz_correlacao(self, df: pd.DataFrame, arquivo: str = None) -> None:
        """Mapa de calor da matriz de correlação."""
        import seaborn as sns
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        corr = df.corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                   center=0, square=True, linewidths=0.5, ax=ax,
                   cbar_kws={'shrink': 0.8})
        
        ax.set_title('Matriz de Correlação', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def importancia_variaveis(self, variaveis: list, importancias: list,
                              arquivo: str = None) -> None:
        """Gráfico de importância das variáveis."""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        idx = np.argsort(importancias)
        ax.barh(range(len(variaveis)), np.array(importancias)[idx], color='#1E88E5')
        ax.set_yticks(range(len(variaveis)))
        ax.set_yticklabels(np.array(variaveis)[idx])
        ax.set_xlabel('Importância')
        ax.set_title('Importância das Variáveis', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        if arquivo:
            plt.savefig(f'{self.diretorio}/{arquivo}.png', dpi=150, bbox_inches='tight')
        plt.close()
