# 03 - Estrategias de Otimizacao do Harness
## Otimizacoes Ponta a Ponta para DeepSeek V4-Pro no Hermes-Agent

---

## Introducao

Este documento apresenta 10 estrategias de otimizacao do harness (codigo que determina que informacoes coletar, armazenar, recuperar e apresentar ao modelo) para maximizar a eficacia do DeepSeek V4-Pro em workflows agenticos no Hermes-Agent. Cada estrategia inclui: problema, solucao, codigo de implementacao, e integracao com a arquitetura existente do Hermes.

---

## Estrategia 1: Reasoning Content Pipeline Completo

### Problema
O campo `reasoning_content` nao e persistente entre turnos, causando crash HTTP 400 em multi-turn. Tres camadas do pipeline falham:
1. Extracao da resposta (V4-Pro usa `content[]`, nao `reasoning_content`)
2. Persistencia no DB (gateway/run.py dropa o campo no rebuild)
3. Injecao na request (auxiliary/cron paths nao preservam)

### Solucao: Pipeline de 3 estagios

```python
# agent/deepseek_v4_reasoning_pipeline.py
"""
Pipeline completo de gerenciamento de reasoning_content para DeepSeek V4.
Integra-se ao AIAgent via hooks no loop principal.
"""

import json
from typing import Dict, List, Optional, Any

class DeepSeekV4ReasoningPipeline:
    """
    Gerencia o ciclo completo do reasoning_content para compliance 
    com a API DeepSeek V4.
    
    O V4-Pro retorna thinking em dois formatos possiveis:
    1. content[] array com type=thinking/output (novo formato V4)
    2. reasoning_content campo top-level (formato compatibilidade)
    
    Este pipeline normaliza ambos para reasoning_content no storage,
    e re-hidrata corretamente nas requests.
    """
    
    # Modelos que requerem reasoning_content echo
    V4_MODELS = {"deepseek-v4-pro", "deepseek-v4-flash"}
    V4_PROVIDERS = {"deepseek", "deepseek-v4"}
    
    def __init__(self, model: str, provider: str):
        self.model = model.lower()
        self.provider = provider.lower()
        self.is_v4 = self._detect_v4()
    
    def _detect_v4(self) -> bool:
        """Detecta se o modelo/provider atual requer tratamento V4."""
        if any(m in self.model for m in self.V4_MODELS):
            return True
        if any(p in self.provider for p in self.V4_PROVIDERS):
            return True
        if "deepseek" in self.model and "v4" in self.model:
            return True
        return False
    
    def extract_from_response(self, api_response: dict) -> tuple[str, str]:
        """
        Extrai thinking content da resposta API.
        
        Returns:
            (reasoning_content, output_content) - ambos strings
        """
        if not self.is_v4:
            # Fallback: retorna reasoning_content padrao se existir
            return (
                api_response.get("reasoning_content", ""),
                api_response.get("content", "")
            )
        
        content = api_response.get("content", "")
        
        # Formato V4: content array com type=thinking/output
        if isinstance(content, list):
            thinking_parts = []
            output_parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "thinking":
                        thinking_parts.append(item.get("thinking", ""))
                    elif item.get("type") == "output":
                        output_parts.append(item.get("output", ""))
            return "\n".join(thinking_parts), "\n".join(output_parts)
        
        # Formato legacy: reasoning_content campo top-level
        reasoning = api_response.get("reasoning_content", "")
        if not reasoning and isinstance(content, str):
            # Tenta extrair de <think> tags no content
            reasoning = self._extract_think_tags(content)
        
        return reasoning, content if isinstance(content, str) else ""
    
    def _extract_think_tags(self, content: str) -> str:
        """Extrai conteudo de <think>...</think> tags."""
        if "<think>" in content and "</think>" in content:
            start = content.index("<think>") + 7
            end = content.index("</think>")
            return content[start:end].strip()
        return ""
    
    def inject_into_request(self, messages: list) -> list:
        """
        Garante que todo assistant message tenha reasoning_content
        quando o modelo V4 esta em thinking mode.
        
        Deve ser chamado ANTES de toda chamada API para DeepSeek V4.
        """
        if not self.is_v4:
            return messages
        
        for msg in messages:
            if msg.get("role") == "assistant":
                # Se nao tem reasoning_content, inicializa com ""
                if "reasoning_content" not in msg:
                    msg["reasoning_content"] = ""
                
                # Se tem tool_calls, reasoning_content e OBRIGATORIO
                if msg.get("tool_calls") and not msg.get("reasoning_content"):
                    msg["reasoning_content"] = ""
        
        return messages
    
    def normalize_for_storage(self, message: dict) -> dict:
        """
        Normaliza mensagem para storage no DB.
        Converte content[] para reasoning_content campo simples.
        """
        if not self.is_v4:
            return message
        
        content = message.get("content", "")
        if isinstance(content, list):
            reasoning, output = self.extract_from_response(message)
            message["reasoning_content"] = reasoning
            message["content"] = output
        
        return message


# Hook de integracao com AIAgent (run_agent.py)
# Inserir no inicio de _build_api_messages() ou similar:

def _apply_deepseek_v4_reasoning_pipeline(agent, messages: list) -> list:
    """
    Hook para aplicar o reasoning pipeline do V4.
    Chamado automaticamente quando provider/modelo V4 e detectado.
    """
    pipeline = DeepSeekV4ReasoningPipeline(
        model=agent.current_model or "",
        provider=agent.current_provider or ""
    )
    return pipeline.inject_into_request(messages)
```

### Integracao com Gateway

```python
# Fix para gateway/run.py (~linha 9939)
# Substituir o bloco existente por:

if role == "assistant":
    for _rkey in ("reasoning", "reasoning_content",  # ← ADICIONADO
                  "reasoning_details",
                  "codex_reasoning_items"):
        _rval = msg.get(_rkey)
        if _rval is not None:  # ← was: if _rval:
            entry[_rkey] = _rval
```

---

## Estrategia 2: Dual-Parser Tool Call System

### Problema
~11% das tool calls do V4-Pro vem como texto plano no campo `content` em vez de `tool_calls` estruturado. Parser atual so suporta v3/v3.1.

### Solucao: Parser dual com fallback

```python
# agent/deepseek_v4_tool_parser.py
"""
Parser de tool calls para DeepSeek V4 com suporte a:
1. Formato estruturado (tool_calls field)
2. Formato DSML XML (<|DSML|tool_calls>)
3. Formato texto plano (fallback regex)
"""

import re
import json
from typing import List, Dict, Optional, Any
from xml.etree import ElementTree as ET

class DeepSeekV4ToolParser:
    """
    Parser primario (estruturado) com fallback para texto plano.
    """
    
    DSML_PATTERN = re.compile(
        r'<\|DSML\|tool_calls>\s*(.*?)\s*</\|DSML\|tool_calls>',
        re.DOTALL | re.IGNORECASE
    )
    
    TOOL_CALL_TEXT_PATTERN = re.compile(
        r'(?:[\w_]+:)?\s*(\w+)\s*\{([\s\S]*?)\}',
        re.DOTALL
    )
    
    def __init__(self, available_tools: Optional[List[dict]] = None):
        self.available_tools = available_tools or []
        self.tool_names = self._extract_tool_names()
    
    def _extract_tool_names(self) -> set:
        """Extrai nomes de ferramentas disponiveis."""
        names = set()
        for tool in self.available_tools:
            if isinstance(tool, dict):
                func = tool.get("function", {})
                if isinstance(func, dict):
                    names.add(func.get("name", ""))
        return names
    
    def parse(self, response: dict) -> List[dict]:
        """
        Parse tool calls da resposta do modelo.
        Tenta formato estruturado primeiro, depois fallback.
        """
        # Tentativa 1: formato estruturado padrao
        if response.get("tool_calls"):
            return self._parse_structured(response["tool_calls"])
        
        content = self._extract_text_content(response)
        if not content:
            return []
        
        # Tentativa 2: tags DSML
        dsml_calls = self._parse_dsml(content)
        if dsml_calls:
            return dsml_calls
        
        # Tentativa 3: formato texto plano
        if self._looks_like_tool_call(content):
            return self._parse_text_fallback(content)
        
        return []
    
    def _extract_text_content(self, response: dict) -> str:
        """Extrai texto do campo content, lidando com diferentes formatos."""
        content = response.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            # Formato V4: extrai output parts
            parts = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "output":
                        parts.append(item.get("output", ""))
                    elif item.get("type") == "text":
                        parts.append(item.get("text", ""))
            return "\n".join(parts)
        return str(content) if content else ""
    
    def _parse_structured(self, tool_calls: list) -> List[dict]:
        """Parse tool calls ja estruturadas."""
        return tool_calls
    
    def _parse_dsml(self, content: str) -> List[dict]:
        """Parse formato DSML XML."""
        calls = []
        
        # Extrai bloco DSML
        match = self.DSML_PATTERN.search(content)
        if not match:
            return []
        
        dsml_block = f"<tool_calls>{match.group(1)}</tool_calls>"
        
        try:
            root = ET.fromstring(dsml_block)
            for invoke in root.findall("invoke"):
                tool_name = invoke.get("name", "")
                params = {}
                
                for param in invoke.findall("parameter"):
                    param_name = param.get("name", "")
                    is_string = param.get("string", "false").lower() == "true"
                    value = param.text or ""
                    
                    if not is_string:
                        try:
                            value = json.loads(value)
                        except json.JSONDecodeError:
                            pass  # mantem como string
                    
                    params[param_name] = value
                
                calls.append({
                    "id": f"call_dsml_{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(params)
                    }
                })
        except ET.ParseError:
            pass
        
        return calls
    
    def _looks_like_tool_call(self, content: str) -> bool:
        """Heuristica para detectar se conteudo parece tool call."""
        if any(marker in content for marker in [
            "<|DSML|", "<tool_call>", "<invoke", "_execute"
        ]):
            return True
        
        # Verifica se contem nome de tool conhecida + JSON
        for tool_name in self.tool_names:
            if tool_name in content and "{" in content:
                return True
        
        return False
    
    def _parse_text_fallback(self, content: str) -> List[dict]:
        """Extrai tool calls de texto usando regex."""
        calls = []
        
        for match in self.TOOL_CALL_TEXT_PATTERN.finditer(content):
            tool_name = match.group(1)
            args_str = match.group(2)
            
            if tool_name not in self.tool_names:
                continue
            
            try:
                args = json.loads("{" + args_str + "}")
                calls.append({
                    "id": f"call_text_{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "arguments": json.dumps(args)
                    }
                })
            except (json.JSONDecodeError, ValueError):
                continue
        
        return calls
```

---

## Estrategia 3: Model Router Adaptativo (Pro vs Flash)

### Problema
V4-Flash supera V4-Pro em tarefas agenticas simples a 12x menor custo. V4-Pro desperdica tokens de raciocinio em tarefas triviais.

### Solucao: Roteador com selecao dinamica de reasoning effort

```python
# agent/deepseek_v4_router.py
"""
Roteador adaptativo entre V4-Pro e V4-Flash com selecao
dinamica de reasoning effort.
"""

from dataclasses import dataclass
from typing import Optional

@dataclass
class RoutingDecision:
    model: str
    reasoning_effort: str  # "none", "high", "max"
    max_tokens: int
    context_reserve: int

class DeepSeekV4AdaptiveRouter:
    """
    Roteia tarefas entre V4-Pro e V4-Flash com selecao
    dinamica de reasoning effort baseada em heuristics.
    """
    
    COST_RATIO = 12.4  # Pro / Flash
    
    # Thresholds de decisao
    PRO_MIN_CONTEXT = 200_000
    PRO_MIN_COMPLEXITY = 0.6
    FLASH_MAX_CONTEXT = 524_288  # 512K
    
    # Tarefas simples -> Flash
    SIMPLE_TASKS = {
        "file_read", "simple_chat", "echo", "hello",
        "date", "time", "weather_check", "news_brief"
    }
    
    # Tarefas complexas -> Pro
    COMPLEX_TASKS = {
        "refactor_large", "debug_complex", "architecture_review",
        "codebase_analysis", "multi_file_edit", "terminal_session",
        "security_audit", "performance_analysis"
    }
    
    def __init__(self, config: dict):
        self.flash_model = config.get("flash_model", "deepseek-v4-flash")
        self.pro_model = config.get("pro_model", "deepseek-v4-pro")
        self.default_effort = config.get("default_reasoning", "high")
    
    def route(self, task_description: str, context_tokens: int,
              has_tools: bool = False, 
              estimated_turns: int = 1) -> RoutingDecision:
        """
        Decide qual modelo e modo usar.
        
        Args:
            task_description: descricao da tarefa
            context_tokens: tokens de contexto atuais
            has_tools: se a tarefa usa ferramentas
            estimated_turns: numero estimado de turns
        """
        complexity = self._estimate_complexity(
            task_description, context_tokens, has_tools, estimated_turns
        )
        
        # Contexto > 512K requer Pro
        if context_tokens > self.FLASH_MAX_CONTEXT:
            return RoutingDecision(
                model=self.pro_model,
                reasoning_effort="max",
                max_tokens=32_768,
                context_reserve=384_000  # Think Max requirement
            )
        
        # Alta complexidade -> Pro
        if complexity > self.PRO_MIN_COMPLEXITY:
            return RoutingDecision(
                model=self.pro_model,
                reasoning_effort="high",
                max_tokens=16_384,
                context_reserve=100_000
            )
        
        # Media complexidade -> Flash com high reasoning
        if complexity > 0.4:
            return RoutingDecision(
                model=self.flash_model,
                reasoning_effort="high",
                max_tokens=8_192,
                context_reserve=50_000
            )
        
        # Baixa complexidade -> Flash sem reasoning
        return RoutingDecision(
            model=self.flash_model,
            reasoning_effort="none",
            max_tokens=4_096,
            context_reserve=10_000
        )
    
    def _estimate_complexity(self, task: str, context_tokens: int,
                            has_tools: bool, estimated_turns: int) -> float:
        """Estimativa de complexidade 0.0-1.0."""
        score = min(context_tokens / 200_000, 0.4)
        
        if has_tools:
            score += 0.15
        
        score += min(estimated_turns / 20, 0.2)
        
        task_lower = task.lower()
        
        for indicator in ["refactor", "debug", "audit", "architecture",
                         "multi-file", "dependencies", "performance",
                         "security", "optimize"]:
            if indicator in task_lower:
                score += 0.25
                break
        
        for simple in self.SIMPLE_TASKS:
            if simple in task_lower:
                score -= 0.2
                break
        
        return max(0.0, min(score, 1.0))
```

---

## Estrategia 4: Circuit Breaker e Resiliencia

### Problema
Gateway crasha em vez de fazer fallback; rate limits causam loops infinitos.

### Solucao: Circuit breaker com exponential backoff

```python
# agent/circuit_breaker.py
"""
Circuit breaker para estabilidade do gateway com DeepSeek V4-Pro.
"""

import time
import random
from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, Optional, Callable
import logging

logger = logging.getLogger(__name__)

class CircuitState(Enum):
    CLOSED = "closed"      # Normal
    OPEN = "open"          # Falhou, nao tenta
    HALF_OPEN = "half_open"  # Testando recuperacao

@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 5
    recovery_timeout: float = 300  # 5 minutos
    half_open_max_calls: int = 2
    backoff_base: float = 2.0
    backoff_max: float = 300.0
    retryable_status: set = field(default_factory=lambda: {429, 500, 503})
    non_retryable_status: set = field(default_factory=lambda: {400, 401, 403, 422})

class ProviderCircuitBreaker:
    """
    Circuit breaker por provider/modelo.
    """
    
    def __init__(self, config: CircuitBreakerConfig = None):
        self.config = config or CircuitBreakerConfig()
        self._circuits: Dict[str, dict] = {}
    
    def _get_circuit(self, provider_model: str) -> dict:
        if provider_model not in self._circuits:
            self._circuits[provider_model] = {
                "state": CircuitState.CLOSED,
                "failures": 0,
                "last_failure": 0,
                "half_open_calls": 0
            }
        return self._circuits[provider_model]
    
    def call(self, provider_model: str, operation: Callable, fallback: Callable):
        """
        Executa operacao com protecao de circuit breaker.
        
        Args:
            provider_model: identificador unico "provider/model"
            operation: funcao a executar
            fallback: funcao de fallback se circuito aberto
        """
        circuit = self._get_circuit(provider_model)
        
        # Circuito aberto
        if circuit["state"] == CircuitState.OPEN:
            elapsed = time.time() - circuit["last_failure"]
            if elapsed < self.config.recovery_timeout:
                logger.warning(f"Circuit OPEN for {provider_model}, using fallback")
                return fallback()
            # Timeout passou, tenta half-open
            circuit["state"] = CircuitState.HALF_OPEN
            circuit["half_open_calls"] = 0
        
        try:
            result = operation()
            self._record_success(circuit)
            return result
            
        except Exception as e:
            status = getattr(e, "status_code", 500)
            
            # Erro nao-retryable: fallback imediato
            if status in self.config.non_retryable_status:
                self._record_failure(circuit)
                return fallback()
            
            # Erro retryable
            if status in self.config.retryable_status:
                self._record_failure(circuit)
                
                if circuit["failures"] >= self.config.failure_threshold:
                    circuit["state"] = CircuitState.OPEN
                    logger.error(f"Circuit OPENED for {provider_model}")
                    return fallback()
            
            raise
    
    def _record_success(self, circuit: dict):
        if circuit["state"] == CircuitState.HALF_OPEN:
            circuit["half_open_calls"] += 1
            if circuit["half_open_calls"] >= self.config.half_open_max_calls:
                circuit["state"] = CircuitState.CLOSED
                circuit["failures"] = 0
        else:
            circuit["failures"] = max(0, circuit["failures"] - 1)
    
    def _record_failure(self, circuit: dict):
        circuit["failures"] += 1
        circuit["last_failure"] = time.time()
```

---

## Estrategia 5: Seguranca Imutavel e Segmentacao de Memoria

### Problema
Modelo pode otimizar regras de seguranca durante compressao de memorias.

### Solucao: Arquitetura de memoria segmentada

```python
# agent/segmented_memory.py
"""
Camada de memoria com segmentacao security vs operational.
"""

from enum import Enum
from typing import Dict, List, Optional
import hashlib

class SegmentType(Enum):
    SECURITY = "security"      # Imutavel
    PROJECT = "project"        # Comprimivel
    CONVERSATION = "conversation"  # Comprimivel, com TTL
    SYSTEM = "system"          # Read-only para o agente

class SegmentedMemoryLayer:
    """
    Memoria segmentada com controles de acesso por segmento.
    """
    
    SEGMENT_CONFIG = {
        SegmentType.SECURITY: {
            "immutable": True,
            "compressible": False,
            "audit_all": True,
            "prefix": "CRITICAL_SECURITY_RULE"
        },
        SegmentType.PROJECT: {
            "immutable": False,
            "compressible": True,
            "ttl_days": None,
            "prefix": "PROJECT_CONTEXT"
        },
        SegmentType.CONVERSATION: {
            "immutable": False,
            "compressible": True,
            "ttl_days": 30,
            "prefix": "CONVERSATION_HISTORY"
        },
        SegmentType.SYSTEM: {
            "immutable": True,
            "compressible": False,
            "audit_all": True,
            "prefix": "SYSTEM_CONFIGURATION"
        }
    }
    
    def __init__(self, db_connection):
        self.db = db_connection
    
    def store(self, segment: SegmentType, key: str, value: str,
              metadata: dict = None):
        """Armazena entrada em segmento especifico."""
        config = self.SEGMENT_CONFIG[segment]
        
        entry = {
            "segment": segment.value,
            "key": key,
            "value": value,
            "immutable": config["immutable"],
            "metadata": metadata or {}
        }
        
        # Audit log para segmentos sensiveis
        if config.get("audit_all"):
            self._audit_log("STORE", segment, key)
        
        self.db.insert_memory(entry)
    
    def modify(self, segment: SegmentType, key: str, value: str) -> bool:
        """
        Modifica entrada. Retorna False se segmento for imutavel.
        """
        config = self.SEGMENT_CONFIG[segment]
        
        if config["immutable"]:
            self._audit_log("BLOCKED_MODIFY", segment, key)
            raise SecurityViolation(
                f"Cannot modify immutable segment: {segment.value}"
            )
        
        self._audit_log("MODIFY", segment, key)
        return self.db.update_memory(segment.value, key, value)
    
    def get_for_prompt(self, segments: List[SegmentType] = None) -> str:
        """
        Constroi bloco de memoria para injecao no prompt.
        Segmentos imutaveis sempre incluidos.
        """
        segments = segments or list(SegmentType)
        parts = []
        
        for segment in segments:
            config = self.SEGMENT_CONFIG[segment]
            entries = self.db.get_memory_by_segment(segment.value)
            
            if entries:
                parts.append(f"### {config['prefix']}")
                for entry in entries:
                    parts.append(f"- {entry['key']}: {entry['value']}")
        
        return "\n".join(parts)
    
    def compress_eligible(self) -> Dict[SegmentType, int]:
        """
        Retorna segmentos elegiveis para compressao.
        Segmentos imutaveis nunca sao retornados.
        """
        eligible = {}
        for segment, config in self.SEGMENT_CONFIG.items():
            if config["compressible"]:
                count = self.db.count_segment_entries(segment.value)
                if count > 0:
                    eligible[segment] = count
        return eligible
    
    def _audit_log(self, action: str, segment: SegmentType, key: str):
        """Registra acao em audit log."""
        logger.info(f"[AUDIT] {action}: {segment.value}/{key}")

class SecurityViolation(Exception):
    pass
```

---

## Estrategia 6: Compressao Hierarquica com Awareness de 1M Tokens

### Problema
A janela de 1M e subutilizada; compressao generica nao espelha CSA/HCA.

### Solucao: Compressao em 3 camadas (Full Fidelity / CSA / HCA)

```python
# agent/hybrid_context_compressor.py
"""
Compressao de contexto que replica a logica CSA/HCA do DeepSeek V4.
"""

from typing import List, Dict
import json

class HybridContextCompressor:
    """
    Compressao hierarquica em 3 camadas:
    1. Full Fidelity: system prompt + ultimas N mensagens
    2. CSA-like: mensagens recentes com sumario leve  
    3. HCA-like: mensagens antigas com compressao agressiva
    """
    
    def __init__(self, llm_summarizer, config: dict = None):
        self.llm = llm_summarizer
        self.config = config or {}
        
        # Thresholds default
        self.full_fidelity_count = self.config.get("full_fidelity_count", 6)
        self.csa_window_size = self.config.get("csa_window_size", 40)
        self.hca_compress_ratio = self.config.get("hca_compress_ratio", 8)
    
    def compress(self, messages: List[dict], max_tokens: int,
                 model_mode: str = "pro") -> List[dict]:
        """
        Comprime mensagens para caber em max_tokens.
        
        Estrategia:
        - Camada 1 (Full Fidelity): system + ultimas 6 mensagens
        - Camada 2 (CSA-like): proximas 40 mensagens, sumario por janelas
        - Camada 3 (HCA-like): restante, sumario global
        """
        if not messages:
            return messages
        
        # Separa system messages
        system_msgs = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]
        
        # Camada 1: Full Fidelity (sempre preservado)
        recent_msgs = non_system[-self.full_fidelity_count:]
        remaining = non_system[:-self.full_fidelity_count]
        
        # Camada 2: CSA-like (sumario por janelas)
        csa_msgs = remaining[-self.csa_window_size:]
        old_msgs = remaining[:-self.csa_window_size]
        
        compressed = list(system_msgs)
        
        # Camada 3: HCA compressao agressiva
        if old_msgs:
            hca_summary = self._hca_compress(old_msgs)
            compressed.append(hca_summary)
        
        # Camada 2: CSA compressao leve
        if csa_msgs:
            csa_summaries = self._csa_compress(csa_msgs)
            compressed.extend(csa_summaries)
        
        # Camada 1: Full fidelity
        compressed.extend(recent_msgs)
        
        return compressed
    
    def _csa_compress(self, messages: List[dict]) -> List[dict]:
        """
        Compressed Sparse Attention-like: sumario por clusters.
        Agrupa mensagens relacionadas e gera sumario por cluster.
        """
        # Agrupa em janelas de 10 mensagens
        window_size = 10
        clusters = [
            messages[i:i + window_size]
            for i in range(0, len(messages), window_size)
        ]
        
        summaries = []
        for i, cluster in enumerate(clusters):
            # Extrai conteudo para sumarizacao
            contents = []
            tool_calls = []
            for msg in cluster:
                contents.append(f"[{msg.get('role')}] {str(msg.get('content', ''))[:200]}")
                if msg.get('tool_calls'):
                    tool_calls.extend([tc.get('function', {}).get('name', '?') 
                                     for tc in msg['tool_calls']])
            
            cluster_text = "\n".join(contents)
            
            # Gera sumario
            summary = self.llm.summarize(
                text=cluster_text,
                max_tokens=100,
                instruction="Preserve tool calls, decisions, and outcomes"
            )
            
            summary_msg = {
                "role": "system",
                "content": f"[Summary of messages {i*window_size}-{(i+1)*window_size}]: {summary}"
            }
            
            if tool_calls:
                summary_msg["content"] += f"\nTools used: {', '.join(set(tool_calls))}"
            
            summaries.append(summary_msg)
        
        return summaries
    
    def _hca_compress(self, messages: List[dict]) -> dict:
        """
        Heavily Compressed Attention-like: sumario global.
        Comprime todo o historico antigo em um unico sumario.
        """
        # Extrai informacoes criticas
        tools_used = set()
        decisions = []
        facts = []
        
        for msg in messages:
            if msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    tools_used.add(tc.get("function", {}).get("name", "?"))
            
            content = str(msg.get("content", ""))
            if len(content) > 50:  # So conteudo substancial
                facts.append(f"[{msg.get('role')}] {content[:150]}")
        
        full_text = "\n".join(facts[:50])  # Limita para nao sobrecarregar
        
        global_summary = self.llm.summarize(
            text=full_text,
            max_tokens=300,
            instruction=(
                "Create a comprehensive summary preserving: "
                "1) Key decisions made, 2) Tools executed and their outcomes, "
                "3) Important facts discovered, 4) Current state"
            )
        )
        
        summary_text = f"[Historical summary ({len(messages)} messages)]\n{global_summary}"
        if tools_used:
            summary_text += f"\nTools used in this period: {', '.join(tools_used)}"
        
        return {
            "role": "system",
            "content": summary_text
        }
```

---

## Estrategia 7: Provider-Aware Request Shaping

### Problema
Providers tem limitacoes diferentes; requisicoes devem ser adaptadas.

### Solucao: Shaping dinamico por provider

```python
# agent/provider_request_shaper.py
"""
Adapta requisicoes para respeitar limitacoes de cada provider.
"""

from typing import List, Dict, Optional

class ProviderRequestShaper:
    """
    Configuracoes por provider para DeepSeek V4.
    """
    
    PROVIDER_PROFILES = {
        "deepseek": {
            "max_context": 1_000_000,
            "supports_reasoning": True,
            "requires_reasoning_echo": True,
            "supports_tool_calls": True,
            "max_tools": 128,
            "thinking_param": "thinking",  # DeepSeek usa 'thinking'
            "reasoning_param": None,
        },
        "deepinfra-fp4": {
            "max_context": 66_000,
            "supports_reasoning": True,
            "requires_reasoning_echo": True,
            "supports_tool_calls": True,
            "thinking_param": "thinking",
        },
        "together": {
            "max_context": 524_288,
            "supports_reasoning": True,
            "requires_reasoning_echo": True,
        },
        "openrouter-io-net": {
            "max_context": 1_000_000,
            "rpm_limit": 40,
            "circuit_breaker": True,
            "thinking_param": "thinking",
        },
        "fireworks": {
            "max_context": 1_000_000,
            "supports_tool_calls": True,
        },
        "novita": {
            "max_context": 1_000_000,
        }
    }
    
    def shape_request(self, messages: List[dict], tools: List[dict],
                      provider: str, model: str,
                      reasoning_config: dict = None) -> dict:
        """
        Adapta requisicao para o provider especifico.
        """
        profile = self.PROVIDER_PROFILES.get(provider, {})
        
        # Trunca contexto ao maximo do provider
        max_ctx = profile.get("max_context", 128_000)
        shaped_msgs = self._truncate_context(messages, max_ctx)
        
        # Injeta reasoning_content se requerido
        if profile.get("requires_reasoning_echo"):
            shaped_msgs = self._inject_reasoning(shaped_msgs)
        
        # Configura thinking/reasoning
        extra_body = {}
        thinking_param = profile.get("thinking_param")
        if thinking_param and reasoning_config:
            if model.lower().startswith("deepseek-v"):
                enabled = reasoning_config.get("enabled", True)
                extra_body[thinking_param] = {
                    "type": "enabled" if enabled else "disabled"
                }
        
        # Filtra tools se necessario
        max_tools = profile.get("max_tools", 128)
        shaped_tools = tools[:max_tools] if tools else None
        
        return {
            "messages": shaped_msgs,
            "tools": shaped_tools,
            "tool_choice": "auto" if shaped_tools else None,
            "extra_body": extra_body if extra_body else None
        }
    
    def _truncate_context(self, messages: List[dict], max_tokens: int) -> List[dict]:
        """Trunca mensagens para caber no limite de tokens."""
        # Estimativa simples: ~4 chars/token
        total_chars = max_tokens * 4
        result = []
        current_chars = 0
        
        # Sempre inclui system messages
        for msg in messages:
            if msg.get("role") == "system":
                result.append(msg)
                current_chars += len(str(msg.get("content", "")))
        
        # Adiciona mensagens recentes ate o limite
        for msg in reversed(messages):
            if msg.get("role") != "system":
                msg_chars = len(str(msg.get("content", "")))
                if current_chars + msg_chars > total_chars and len(result) > 1:
                    break
                result.append(msg)
                current_chars += msg_chars
        
        # Reordena: system + historicas + recentes
        non_system = [m for m in result if m.get("role") != "system"]
        system = [m for m in result if m.get("role") == "system"]
        return system + list(reversed(non_system))
    
    def _inject_reasoning(self, messages: List[dict]) -> List[dict]:
        """Garante reasoning_content em todas as mensagens assistant."""
        for msg in messages:
            if msg.get("role") == "assistant":
                if "reasoning_content" not in msg:
                    msg["reasoning_content"] = ""
        return messages
```

---

## Estrategia 8: Quick Instructions Integration

### Problema
Tokens especiais do V4-Pro (`<|action|>`, `<|title|>`, etc.) nao sao utilizados pelo Hermes, desperdicando oportunidade de melhorar TTFT e precisao de tarefas auxiliares.

### Solucao: Wrapper para tarefas auxiliares

```python
# agent/quick_instructions.py
"""
Integracao com Quick Instructions do DeepSeek V4.
Reutiliza KV cache para tarefas auxiliares sem prefill redundante.
"""

class QuickInstructions:
    """
    Tokens especiais que reutilizam KV cache computado.
    """
    
    TOKENS = {
        "action": "<|action|>",      # Determina se precisa web search
        "title": "<|title|>",        # Gera titulo de conversacao
        "query": "<|query|>",        # Gera queries de busca
        "authority": "<|authority|>", # Classifica demanda por autoridade
        "domain": "<|domain|>",      # Identifica dominio
        "extract_url": "<|extracted_url|>", # URL deve ser fetch
        "read_url": "<|read_url|>",  # Leitura de URL
    }
    
    def __init__(self, api_client):
        self.api = api_client
    
    async def should_search(self, user_prompt: str, 
                          existing_kv_cache: dict = None) -> bool:
        """
        Determina se prompt requer web search ou pode ser respondido diretamente.
        Reutiliza KV cache se fornecido.
        """
        response = await self.api.complete(
            prompt=f"{user_prompt}{self.TOKENS['action']}",
            kv_cache=existing_kv_cache,
            max_tokens=10
        )
        return "search" in response.lower() or "lookup" in response.lower()
    
    async def generate_title(self, first_response: str,
                            existing_kv_cache: dict = None) -> str:
        """Gera titulo conciso apos primeira resposta assistant."""
        response = await self.api.complete(
            prompt=f"{first_response}{self.TOKENS['title']}",
            kv_cache=existing_kv_cache,
            max_tokens=50
        )
        return response.strip()
    
    async def generate_search_queries(self, user_prompt: str,
                                     existing_kv_cache: dict = None) -> list:
        """Gera queries de busca otimizadas."""
        response = await self.api.complete(
            prompt=f"{user_prompt}{self.TOKENS['query']}",
            kv_cache=existing_kv_cache,
            max_tokens=200
        )
        # Parse queries do resultado
        return [q.strip() for q in response.split("\n") if q.strip()]
    
    async def classify_domain(self, user_prompt: str,
                             existing_kv_cache: dict = None) -> str:
        """Identifica dominio do prompt para routing especializado."""
        response = await self.api.complete(
            prompt=f"{user_prompt}{self.TOKENS['domain']}",
            kv_cache=existing_kv_cache,
            max_tokens=30
        )
        return response.strip().lower()
```

---

## Estrategia 9: Observabilidade e Metricas

### Solucao: Instrumentacao completa

```python
# agent/deepseek_v4_observability.py
"""
Observabilidade especifica para operacao com DeepSeek V4.
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List
from collections import defaultdict

@dataclass
class V4Metrics:
    """Metricas de uma sessao com V4-Pro."""
    
    # Latencia
    ttft_ms: float = 0.0  # Time to first token
    tfat_ms: float = 0.0  # Time to first answer token
    tps: float = 0.0      # Tokens per second
    
    # Tokens
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    
    # Estabilidade
    tool_calls_total: int = 0
    tool_calls_as_text: int = 0
    reasoning_preserved: bool = True
    fallback_activations: int = 0
    circuit_breaker_opens: int = 0
    
    # Custo
    estimated_cost_usd: float = 0.0
    
    # Erros
    errors_400: int = 0
    errors_429: int = 0
    errors_500: int = 0

class DeepSeekV4Observability:
    """Sistema de metricas para monitoramento V4."""
    
    # Precos por 1M tokens (atualizar conforme necessario)
    PRICING = {
        "deepseek-v4-pro": {"input": 1.74, "output": 3.48},
        "deepseek-v4-flash": {"input": 0.14, "output": 0.28},
    }
    
    def __init__(self):
        self.sessions: Dict[str, V4Metrics] = {}
        self._global = V4Metrics()
    
    def start_session(self, session_id: str, model: str):
        """Inicia tracking de sessao."""
        self.sessions[session_id] = V4Metrics()
        self.sessions[session_id].model = model
    
    def record_api_call(self, session_id: str, 
                       input_tokens: int, output_tokens: int,
                       reasoning_tokens: int, latency_ms: float):
        """Registra chamada API."""
        m = self.sessions.get(session_id)
        if not m:
            return
        
        m.input_tokens += input_tokens
        m.output_tokens += output_tokens
        m.reasoning_tokens += reasoning_tokens
        m.total_tokens += input_tokens + output_tokens + reasoning_tokens
        
        # Calcula custo
        model = getattr(m, 'model', 'deepseek-v4-pro')
        pricing = self.PRICING.get(model, self.PRICING["deepseek-v4-pro"])
        cost = (input_tokens / 1_000_000 * pricing["input"] +
                output_tokens / 1_000_000 * pricing["output"])
        m.estimated_cost_usd += cost
    
    def record_tool_call_format(self, session_id: str, 
                                was_structured: bool):
        """Registra formato de tool call."""
        m = self.sessions.get(session_id)
        if not m:
            return
        m.tool_calls_total += 1
        if not was_structured:
            m.tool_calls_as_text += 1
    
    def record_error(self, session_id: str, status_code: int):
        """Registra erro."""
        m = self.sessions.get(session_id)
        if not m:
            return
        if status_code == 400:
            m.errors_400 += 1
        elif status_code == 429:
            m.errors_429 += 1
        elif status_code >= 500:
            m.errors_500 += 1
    
    def get_session_report(self, session_id: str) -> dict:
        """Gera relatorio de sessao."""
        m = self.sessions.get(session_id)
        if not m:
            return {}
        
        return {
            "tokens": {
                "input": m.input_tokens,
                "output": m.output_tokens,
                "reasoning": m.reasoning_tokens,
                "total": m.total_tokens,
                "reasoning_ratio": (m.reasoning_tokens / max(m.output_tokens, 1))
            },
            "cost_usd": round(m.estimated_cost_usd, 4),
            "tool_calls": {
                "total": m.tool_calls_total,
                "as_text": m.tool_calls_as_text,
                "parse_rate": (1 - m.tool_calls_as_text / max(m.tool_calls_total, 1))
            },
            "errors": {
                "400": m.errors_400,
                "429": m.errors_429,
                "500": m.errors_500
            }
        }
```

---

## Estrategia 10: Interleaved Thinking para Workflows Agenticos

### Problema
O V4-Pro preserva reasoning completo em tool-calling scenarios, mas o Hermes descarta thinking entre turns.

### Solucao: Modo agent-aware de thinking persistence

```python
# agent/interleaved_thinking.py
"""
Gerenciamento de thinking interleaved para DeepSeek V4.
Preserva reasoning completo em cenarios com tool calls.
"""

class InterleavedThinking:
    """
    Implementa a estrategia de thinking do V4-Pro:
    - Com tools: preserva TODO reasoning ao longo da conversa
    - Sem tools: descarta reasoning entre mensagens de usuario
    """
    
    def __init__(self, mode: str = "auto"):
        """
        Args:
            mode: "auto" (detecta por presence de tool calls),
                  "always" (sempre preserva),
                  "never" (nunca preserva)
        """
        self.mode = mode
        self._thinking_history = []
        self._has_tools_in_session = False
    
    def on_tool_call(self):
        """Marca que a sessao usou tool calls."""
        self._has_tools_in_session = True
    
    def should_preserve_thinking(self, messages: list) -> bool:
        """
        Decide se deve preservar thinking baseado no modo.
        """
        if self.mode == "always":
            return True
        if self.mode == "never":
            return False
        # auto: preserva se houve tool calls na sessao
        return self._has_tools_in_session
    
    def prepare_messages_for_api(self, messages: list) -> list:
        """
        Prepara mensagens preservando ou descartando thinking
        conforme a estrategia.
        """
        preserve = self.should_preserve_thinking(messages)
        
        if preserve:
            # Preserva TODO thinking content
            return messages
        
        # Remove thinking de turns anteriores (mantem do turn atual)
        result = []
        for msg in messages:
            msg_copy = dict(msg)
            if msg.get("role") == "assistant":
                # Em modo nao-preserve, remove reasoning de mensagens
                # anteriores mas mantem do turno mais recente
                if msg != messages[-1] or msg.get("role") != "assistant":
                    msg_copy.pop("reasoning_content", None)
            result.append(msg_copy)
        
        return result
    
    def get_thinking_context(self) -> str:
        """Retorna historia de thinking para injecao se necessario."""
        if not self._thinking_history:
            return ""
        return "\n\n".join(
            f"[Turn {i+1}] {t}"
            for i, t in enumerate(self._thinking_history[-5:])  # ultimos 5
        )
```

---

## Resumo das Estrategias

| # | Estrategia | Problema | Componente |
|---|-----------|----------|------------|
| 1 | Reasoning Content Pipeline | HTTP 400 multi-turn | run_agent.py, gateway/run.py |
| 2 | Dual-Parser Tool Calls | 11% tool calls como texto | model_tools.py |
| 3 | Model Router Adaptativo | Pro desperdicado em tarefas simples | runtime_provider.py |
| 4 | Circuit Breaker | Gateway crash loop | gateway/run.py |
| 5 | Seguranca Imutavel | Regras de seguranca apagadas | memory_manager.py |
| 6 | Compressao Hierarquica | 1M window subutilizada | context_compressor.py |
| 7 | Provider-Aware Shaping | Limites por provider ignorados | runtime_provider.py |
| 8 | Quick Instructions | TTFT alto, tarefas auxiliares lentas | auxiliary_client.py |
| 9 | Observabilidade | Falta visibilidade de saude | novo modulo |
| 10 | Interleaved Thinking | Raciocinio perdido entre turns | run_agent.py |
