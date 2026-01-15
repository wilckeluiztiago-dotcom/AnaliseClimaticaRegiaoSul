# -*- coding: utf-8 -*-
"""
Módulo de Logging do Sistema
Modelo de Impacto Climático Econômico - Sul do Brasil
Autor: Luiz Tiago Wilcke
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional
from functools import wraps
import time

from .constantes import DIRETORIO_RESULTADOS


class Logger:
    """
    Sistema de logging personalizado para o modelo.
    Suporta logging para console e arquivo simultaneamente.
    """
    
    _instance: Optional['Logger'] = None
    _initialized: bool = False
    
    def __new__(cls, *args, **kwargs):
        """Implementa padrão Singleton."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(
        self,
        nome: str = 'ModeloClimatico',
        nivel: int = logging.INFO,
        arquivo_log: Optional[str] = None
    ):
        """
        Inicializa o logger.
        
        Parâmetros:
        -----------
        nome : str
            Nome do logger.
        nivel : int
            Nível de logging (DEBUG, INFO, WARNING, ERROR, CRITICAL).
        arquivo_log : str, opcional
            Caminho do arquivo de log.
        """
        if Logger._initialized:
            return
        
        self.nome = nome
        self.nivel = nivel
        self.logger = logging.getLogger(nome)
        self.logger.setLevel(nivel)
        
        # Limpar handlers existentes
        self.logger.handlers = []
        
        # Formato do log
        formato = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        # Handler para console
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(nivel)
        console_handler.setFormatter(formato)
        self.logger.addHandler(console_handler)
        
        # Handler para arquivo
        if arquivo_log is None:
            data_atual = datetime.now().strftime('%Y%m%d_%H%M%S')
            arquivo_log = DIRETORIO_RESULTADOS / f'log_{data_atual}.txt'
        
        self.arquivo_log = Path(arquivo_log)
        self.arquivo_log.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(
            self.arquivo_log, 
            mode='a', 
            encoding='utf-8'
        )
        file_handler.setLevel(nivel)
        file_handler.setFormatter(formato)
        self.logger.addHandler(file_handler)
        
        Logger._initialized = True
        
        self.info(f"Logger inicializado - Arquivo: {self.arquivo_log}")
    
    def debug(self, mensagem: str) -> None:
        """Log de debug."""
        self.logger.debug(mensagem)
    
    def info(self, mensagem: str) -> None:
        """Log de informação."""
        self.logger.info(mensagem)
    
    def warning(self, mensagem: str) -> None:
        """Log de aviso."""
        self.logger.warning(mensagem)
    
    def error(self, mensagem: str) -> None:
        """Log de erro."""
        self.logger.error(mensagem)
    
    def critical(self, mensagem: str) -> None:
        """Log crítico."""
        self.logger.critical(mensagem)
    
    def excecao(self, mensagem: str) -> None:
        """Log de exceção com traceback."""
        self.logger.exception(mensagem)
    
    def separador(self, caractere: str = '=', tamanho: int = 60) -> None:
        """Adiciona uma linha separadora no log."""
        self.info(caractere * tamanho)
    
    def secao(self, titulo: str) -> None:
        """Inicia uma nova seção no log."""
        self.separador()
        self.info(f"  {titulo.upper()}")
        self.separador()
    
    def subsecao(self, titulo: str) -> None:
        """Inicia uma subseção no log."""
        self.info(f"\n{'─' * 40}")
        self.info(f"  {titulo}")
        self.info(f"{'─' * 40}")
    
    def progresso(self, atual: int, total: int, prefixo: str = '') -> None:
        """
        Log de progresso.
        
        Parâmetros:
        -----------
        atual : int
            Valor atual.
        total : int
            Valor total.
        prefixo : str
            Texto prefixo.
        """
        porcentagem = (atual / total) * 100
        self.info(f"{prefixo} {atual}/{total} ({porcentagem:.1f}%)")
    
    def resultado(self, nome: str, valor: float, unidade: str = '') -> None:
        """
        Log de resultado numérico.
        
        Parâmetros:
        -----------
        nome : str
            Nome da métrica.
        valor : float
            Valor numérico.
        unidade : str
            Unidade de medida.
        """
        if unidade:
            self.info(f"  {nome}: {valor:.5f} {unidade}")
        else:
            self.info(f"  {nome}: {valor:.5f}")
    
    def tabela(self, dados: dict, titulo: str = '') -> None:
        """
        Log de dados em formato de tabela.
        
        Parâmetros:
        -----------
        dados : dict
            Dicionário com os dados.
        titulo : str
            Título da tabela.
        """
        if titulo:
            self.info(f"\n{titulo}")
        
        max_chave = max(len(str(k)) for k in dados.keys())
        
        for chave, valor in dados.items():
            if isinstance(valor, float):
                self.info(f"  {str(chave):<{max_chave}} : {valor:.5f}")
            else:
                self.info(f"  {str(chave):<{max_chave}} : {valor}")


def configurar_logger(
    nome: str = 'ModeloClimatico',
    nivel: str = 'INFO',
    arquivo: Optional[str] = None
) -> Logger:
    """
    Configura e retorna uma instância do logger.
    
    Parâmetros:
    -----------
    nome : str
        Nome do logger.
    nivel : str
        Nível de logging ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL').
    arquivo : str, opcional
        Caminho do arquivo de log.
        
    Retorno:
    --------
    Logger
        Instância configurada do logger.
    """
    niveis = {
        'DEBUG': logging.DEBUG,
        'INFO': logging.INFO,
        'WARNING': logging.WARNING,
        'ERROR': logging.ERROR,
        'CRITICAL': logging.CRITICAL
    }
    
    return Logger(nome, niveis.get(nivel.upper(), logging.INFO), arquivo)


def cronometrar(func):
    """
    Decorator para medir tempo de execução de uma função.
    
    Uso:
    ----
    @cronometrar
    def minha_funcao():
        pass
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = Logger()
        
        inicio = time.time()
        logger.info(f"Iniciando: {func.__name__}")
        
        resultado = func(*args, **kwargs)
        
        duracao = time.time() - inicio
        
        if duracao < 60:
            logger.info(f"Concluído: {func.__name__} ({duracao:.2f}s)")
        else:
            minutos = int(duracao // 60)
            segundos = duracao % 60
            logger.info(f"Concluído: {func.__name__} ({minutos}m {segundos:.2f}s)")
        
        return resultado
    
    return wrapper


def log_excecao(func):
    """
    Decorator para capturar e logar exceções.
    
    Uso:
    ----
    @log_excecao
    def minha_funcao():
        pass
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = Logger()
        
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.excecao(f"Erro em {func.__name__}: {e}")
            raise
    
    return wrapper
