# -*- coding: utf-8 -*-
"""
Módulo de Configuração do Sistema
Modelo de Impacto Climático Econômico - Sul do Brasil
Autor: Luiz Tiago Wilcke
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import warnings

from .constantes import (
    DIRETORIO_RAIZ, DIRETORIO_DADOS, DIRETORIO_GRAFICOS,
    DIRETORIO_MAPAS, DIRETORIO_RESULTADOS, PARAMETROS_MODELO,
    CONFIGURACAO_GRAFICOS, PERIODO_ANALISE, PRECISAO
)


@dataclass
class ConfiguracaoModelo:
    """Configurações do modelo econométrico."""
    
    # ARIMA
    arima_max_p: int = 5
    arima_max_d: int = 2
    arima_max_q: int = 5
    
    # SARIMA
    sarima_m: int = 12
    
    # GARCH
    garch_p: int = 1
    garch_q: int = 1
    
    # VAR
    var_max_lags: int = 12
    
    # Regularização
    ridge_alpha_range: Tuple[float, float] = (0.001, 100)
    lasso_alpha_range: Tuple[float, float] = (0.001, 10)
    elasticnet_l1_ratio: float = 0.5
    
    # Validação
    cv_folds: int = 5
    test_size: float = 0.2
    random_state: int = 42
    
    # Intervalos de confiança
    nivel_confianca: float = 0.95
    bootstrap_n: int = 1000


@dataclass
class ConfiguracaoGraficos:
    """Configurações de visualização."""
    
    dpi: int = 150
    figsize_padrao: Tuple[int, int] = (12, 8)
    figsize_grande: Tuple[int, int] = (16, 10)
    figsize_mapa: Tuple[int, int] = (14, 12)
    estilo: str = 'seaborn-v0_8-whitegrid'
    paleta_cores: str = 'viridis'
    formato_exportacao: str = 'png'
    
    cores_estados: Dict[str, str] = field(default_factory=lambda: {
        'RS': '#1E88E5',
        'SC': '#43A047',
        'PR': '#FDD835'
    })
    
    cores_risco: Dict[str, str] = field(default_factory=lambda: {
        'baixo': '#4CAF50',
        'moderado': '#FFEB3B',
        'alto': '#FF9800',
        'muito_alto': '#F44336',
        'extremo': '#9C27B0'
    })


@dataclass
class ConfiguracaoPeriodo:
    """Configurações do período de análise."""
    
    ano_inicio: int = 2000
    ano_fim: int = 2024
    frequencia: str = 'M'
    horizonte_previsao: int = 24


class Configuracao:
    """
    Classe principal de configuração do sistema.
    Gerencia todas as configurações do modelo, gráficos e período de análise.
    """
    
    def __init__(self, arquivo_config: Optional[str] = None):
        """
        Inicializa as configurações.
        
        Parâmetros:
        -----------
        arquivo_config : str, opcional
            Caminho para arquivo JSON de configuração personalizada.
        """
        self.diretorio_raiz = DIRETORIO_RAIZ
        self.diretorio_dados = DIRETORIO_DADOS
        self.diretorio_graficos = DIRETORIO_GRAFICOS
        self.diretorio_mapas = DIRETORIO_MAPAS
        self.diretorio_resultados = DIRETORIO_RESULTADOS
        
        # Configurações padrão
        self.modelo = ConfiguracaoModelo()
        self.graficos = ConfiguracaoGraficos()
        self.periodo = ConfiguracaoPeriodo()
        
        # Precisão numérica
        self.precisao = PRECISAO.copy()
        
        # Carregar configuração personalizada se fornecida
        if arquivo_config and os.path.exists(arquivo_config):
            self._carregar_config(arquivo_config)
        
        # Criar diretórios necessários
        self._criar_diretorios()
        
        # Configurar warnings
        self._configurar_warnings()
    
    def _criar_diretorios(self) -> None:
        """Cria os diretórios necessários se não existirem."""
        diretorios = [
            self.diretorio_dados,
            self.diretorio_graficos,
            self.diretorio_mapas,
            self.diretorio_resultados
        ]
        
        for diretorio in diretorios:
            diretorio.mkdir(parents=True, exist_ok=True)
    
    def _carregar_config(self, arquivo: str) -> None:
        """
        Carrega configurações de um arquivo JSON.
        
        Parâmetros:
        -----------
        arquivo : str
            Caminho do arquivo de configuração.
        """
        try:
            with open(arquivo, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # Atualizar configurações do modelo
            if 'modelo' in config:
                for chave, valor in config['modelo'].items():
                    if hasattr(self.modelo, chave):
                        setattr(self.modelo, chave, valor)
            
            # Atualizar configurações de gráficos
            if 'graficos' in config:
                for chave, valor in config['graficos'].items():
                    if hasattr(self.graficos, chave):
                        setattr(self.graficos, chave, valor)
            
            # Atualizar configurações de período
            if 'periodo' in config:
                for chave, valor in config['periodo'].items():
                    if hasattr(self.periodo, chave):
                        setattr(self.periodo, chave, valor)
            
            # Atualizar precisão
            if 'precisao' in config:
                self.precisao.update(config['precisao'])
                
        except Exception as e:
            warnings.warn(f"Erro ao carregar configuração: {e}")
    
    def _configurar_warnings(self) -> None:
        """Configura o comportamento de warnings."""
        warnings.filterwarnings('ignore', category=FutureWarning)
        warnings.filterwarnings('ignore', category=DeprecationWarning)
    
    def salvar_config(self, arquivo: str) -> None:
        """
        Salva as configurações atuais em um arquivo JSON.
        
        Parâmetros:
        -----------
        arquivo : str
            Caminho do arquivo de destino.
        """
        config = {
            'modelo': {
                'arima_max_p': self.modelo.arima_max_p,
                'arima_max_d': self.modelo.arima_max_d,
                'arima_max_q': self.modelo.arima_max_q,
                'sarima_m': self.modelo.sarima_m,
                'garch_p': self.modelo.garch_p,
                'garch_q': self.modelo.garch_q,
                'var_max_lags': self.modelo.var_max_lags,
                'cv_folds': self.modelo.cv_folds,
                'test_size': self.modelo.test_size,
                'random_state': self.modelo.random_state,
                'nivel_confianca': self.modelo.nivel_confianca,
                'bootstrap_n': self.modelo.bootstrap_n
            },
            'graficos': {
                'dpi': self.graficos.dpi,
                'figsize_padrao': list(self.graficos.figsize_padrao),
                'figsize_grande': list(self.graficos.figsize_grande),
                'figsize_mapa': list(self.graficos.figsize_mapa),
                'estilo': self.graficos.estilo,
                'paleta_cores': self.graficos.paleta_cores,
                'formato_exportacao': self.graficos.formato_exportacao
            },
            'periodo': {
                'ano_inicio': self.periodo.ano_inicio,
                'ano_fim': self.periodo.ano_fim,
                'frequencia': self.periodo.frequencia,
                'horizonte_previsao': self.periodo.horizonte_previsao
            },
            'precisao': self.precisao
        }
        
        with open(arquivo, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=4, ensure_ascii=False)
    
    def obter_caminho_grafico(self, nome: str) -> Path:
        """
        Retorna o caminho completo para um gráfico.
        
        Parâmetros:
        -----------
        nome : str
            Nome do arquivo (com ou sem extensão).
            
        Retorno:
        --------
        Path
            Caminho completo do arquivo.
        """
        if not nome.endswith(f'.{self.graficos.formato_exportacao}'):
            nome = f'{nome}.{self.graficos.formato_exportacao}'
        return self.diretorio_graficos / nome
    
    def obter_caminho_mapa(self, nome: str) -> Path:
        """
        Retorna o caminho completo para um mapa.
        
        Parâmetros:
        -----------
        nome : str
            Nome do arquivo (com ou sem extensão).
            
        Retorno:
        --------
        Path
            Caminho completo do arquivo.
        """
        if not nome.endswith('.html') and not nome.endswith('.png'):
            nome = f'{nome}.png'
        return self.diretorio_mapas / nome
    
    def obter_caminho_resultado(self, nome: str) -> Path:
        """
        Retorna o caminho completo para um resultado.
        
        Parâmetros:
        -----------
        nome : str
            Nome do arquivo.
            
        Retorno:
        --------
        Path
            Caminho completo do arquivo.
        """
        return self.diretorio_resultados / nome
    
    def formatar_numero(self, valor: float, tipo: str = 'padrao') -> str:
        """
        Formata um número de acordo com a precisão configurada.
        
        Parâmetros:
        -----------
        valor : float
            Valor a ser formatado.
        tipo : str
            Tipo de formatação: 'padrao', 'cientifico', 'percentual', 'monetario'.
            
        Retorno:
        --------
        str
            Valor formatado.
        """
        if tipo == 'cientifico':
            return f'{valor:{self.precisao["formato_cientifico"]}}'
        elif tipo == 'percentual':
            return f'{valor:{self.precisao["formato_percentual"]}}'
        elif tipo == 'monetario':
            return f'R$ {valor:{self.precisao["formato_monetario"]}}'
        else:
            return f'{valor:.{self.precisao["casas_decimais"]}f}'
    
    def __repr__(self) -> str:
        return (
            f"Configuracao(\n"
            f"  periodo={self.periodo.ano_inicio}-{self.periodo.ano_fim},\n"
            f"  frequencia={self.periodo.frequencia},\n"
            f"  horizonte_previsao={self.periodo.horizonte_previsao}\n"
            f")"
        )


# Instância global de configuração
config_global = Configuracao()
