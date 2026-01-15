# -*- coding: utf-8 -*-
"""
Módulo de Exportação de Resultados
Autor: Luiz Tiago Wilcke
"""

import json
import csv
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional, Union
import numpy as np
import pandas as pd

from .constantes import DIRETORIO_RESULTADOS, PRECISAO


class Exportador:
    """Exportação de resultados em diversos formatos."""
    
    def __init__(self, diretorio_saida: Optional[Path] = None):
        self.diretorio_saida = diretorio_saida or DIRETORIO_RESULTADOS
        self.diretorio_saida.mkdir(parents=True, exist_ok=True)
        self.precisao = PRECISAO['casas_decimais']
        self.timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    def _formatar_valor(self, valor: Any) -> Any:
        if isinstance(valor, (float, np.floating)):
            return round(float(valor), self.precisao)
        elif isinstance(valor, (np.ndarray, list)):
            return [self._formatar_valor(v) for v in valor]
        return valor
    
    def exportar_csv(self, dados: Union[pd.DataFrame, Dict], nome: str) -> Path:
        if not nome.endswith('.csv'):
            nome += '.csv'
        caminho = self.diretorio_saida / nome
        if isinstance(dados, pd.DataFrame):
            dados.to_csv(caminho, index=True, float_format=f'%.{self.precisao}f')
        else:
            pd.DataFrame(dados).to_csv(caminho, float_format=f'%.{self.precisao}f')
        return caminho
    
    def exportar_json(self, dados: Dict, nome: str) -> Path:
        if not nome.endswith('.json'):
            nome += '.json'
        caminho = self.diretorio_saida / nome
        dados_conv = self._converter_serializavel(dados)
        with open(caminho, 'w', encoding='utf-8') as f:
            json.dump(dados_conv, f, indent=4, ensure_ascii=False)
        return caminho
    
    def _converter_serializavel(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64)):
            return round(float(obj), self.precisao)
        elif isinstance(obj, dict):
            return {k: self._converter_serializavel(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._converter_serializavel(x) for x in obj]
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict('records')
        elif pd.isna(obj):
            return None
        return obj
    
    def exportar_txt(self, conteudo: str, nome: str) -> Path:
        if not nome.endswith('.txt'):
            nome += '.txt'
        caminho = self.diretorio_saida / nome
        with open(caminho, 'w', encoding='utf-8') as f:
            f.write(conteudo)
        return caminho
    
    def exportar_resultados_modelo(self, nome_modelo: str, coefs: Dict, 
                                    stats: Dict, metricas: Dict) -> Path:
        linhas = ["=" * 70, f"RESULTADOS: {nome_modelo.upper()}", "=" * 70]
        linhas.append("\nCOEFICIENTES:")
        for n, v in coefs.items():
            linhas.append(f"  {n}: {v:.5f}")
        linhas.append("\nESTATÍSTICAS:")
        for n, v in stats.items():
            linhas.append(f"  {n}: {v:.5f}" if isinstance(v, float) else f"  {n}: {v}")
        linhas.append("\nMÉTRICAS:")
        for n, v in metricas.items():
            linhas.append(f"  {n}: {v:.5f}" if isinstance(v, float) else f"  {n}: {v}")
        return self.exportar_txt('\n'.join(linhas), f'resultados_{nome_modelo}')
