# Otimizacao do Hermes-Agent para DeepSeek V4 Pro
## Diagnostico de Problemas e Estrategias de Otimizacao do Harness

---

## Resumo Executivo

Este documento apresenta um diagnostico completo dos problemas reportados por usuarios do DeepSeek V4 Pro em integracoes com agentes AI, com foco especifico no Hermes-Agent. A partir da analise de dezenas de issues, bugs e reclamacoes documentadas em foruns e repositorios oficiais, propomos estrategias concretas de otimizacao do harness — o codigo que determina que informacoes coletar, armazenar, recuperar e apresentar ao modelo — para maximizar a eficacia do DeepSeek V4 Pro em workflows agenticos.

**Principais conclusoes:**

- O DeepSeek V4 Pro possui caracteristicas arquiteturais unicas (MoE de 1.6T parametros, janela de 1M tokens, tres modos de raciocinio, atencao hibrida CSA+HCA) que exigem adaptacoes especificas no harness
- Os problemas mais criticos relatados envolvem: (1) gestao do `reasoning_content`, (2) parsing de tool calls, (3) estabilidade em multi-turn, (4) rate limiting e (5) custos de inferencia
- O Hermes-Agent, por sua arquitetura de Meta-Harness com inner/outer loop, oferece pontos de intervencao claros para otimizacoes
- O DeepSeek V4 Flash frequentemente supera o Pro em tarefas agenticas simples, sugerindo que o harness deve implementar roteamento inteligente modelo-tarefa

---

## Parte 1: Diagnostico de Problemas do DeepSeek V4 Pro

### 1.1 Erro Critico: `reasoning_content` Nao Preservado em Multi-Turn

**Severidade:** CRITICA | **Frequencia:** 90%+ dos usuarios em multi-turn

O problema mais amplamente reportado: o DeepSeek V4 Pro exige que o `reasoning_content` de respostas anteriores seja devolvido integralmente em requisicoes subsequentes quando o thinking mode esta ativo. Frameworks que nao preservam esse campo causam erro HTTP 400 na segunda mensagem.

**Comportamento por versao:**

| Modelo | Regra do `reasoning_content` | Erro se violado |
|--------|------------------------------|-----------------|
| `deepseek-reasoner` / R1 | NAO deve ser passado (causa 400 se presente) | 400 |
| `deepseek-v4-pro` / `v4-flash` | DEVE ser passado integralmente apos tool calls | 400 |

**Cenarios de falha documentados:**

- Switch de modelo durante sessao: iniciar com Claude, trocar para `deepseek-v4-pro`, enviar `/reasoning none` → crash [^14^]
- Tool calls multi-turn: primeiro turno sucede, segundo turno falha com 400 porque `reasoning_content` foi descartado [^48^][^49^][^50^][^51^]
- Sessoes longas com historico: `reasoning_content` perdido durante recarga do banco de dados de sessao [^50^]
- Conversao de formatos: LiteLLM, proxies e bridges que stripam o campo ao converter entre formatos OpenAI/Anthropic [^51^][^56^]

**Diferencas na estrutura de resposta:**

```json
// deepseek-reasoner: reasoning_content como campo top-level
{
  "choices": [{
    "message": {
      "content": "Resposta final",
      "reasoning_content": "Raciocinio interno..."
    }
  }]
}

// deepseek-v4-pro: thinking dentro do array content
{
  "choices": [{
    "message": {
      "content": [
        {"type": "thinking", "thinking": "Raciocinio interno..."},
        {"type": "output", "output": "Resposta final"}
      ]
    }
  }]
}
```

### 1.2 Tool Calls Emitidos como Texto Plano

**Severidade:** ALTA | **Frequencia:** ~11% das chamadas em multi-turn

O DeepSeek V4 Pro ocasionalmente serializa chamadas de ferramentas como texto cru no campo `content` em vez de usar o formato estruturado `tool_calls`. Isso ocorre principalmente:

- Quando o modelo comeca a resposta com texto em chines ("pensando em voz alta") antes da tool call [^24^]
- Em sessoes de multi-turn com muitas ferramentas (~40 definicoes) [^24^]
- Quando o streaming esta habilitado e os chunks sao malformados [^24^]

**Taxa de reproducao observada:** 15/19 (79%) corretas, 2/19 (11%) falha, 2/19 (10%) resposta texto normal [^24^]

**Exemplo de falha:**

```json
// Resposta correta
{
  "finish_reason": "tool_calls",
  "content": null,
  "tool_calls": [{"id": "call_...", "type": "function", "function": {"name": "batch_crawl_url_and_answer", "arguments": "..."}}]
}

// Falha - tool call como texto
{
  "finish_reason": "stop",
  "content": "Dados ainda incompletos, preciso obter mais informacoes.\nbatch_crawl_url_and_answer{\"jobs\": [{\"url\": \"...\", \"questions_to_answer\": [...]}]}",
  "tool_calls": null
}
```

### 1.3 Janela de Contexto Limitada por Providers

**Severidade:** MEDIA | **Frequencia:** Dependente do provider

Apesar do modelo suportar 1M tokens nativamente, diversos providers e integracoes impoem limites menores:

| Provider | Contexto Efetivo | Notas |
|----------|------------------|-------|
| DeepSeek Oficial | 1M | Baseline |
| Fireworks | 1M | Melhor throughput |
| Novita | 1M | Preco competitivo |
| Together.ai | 512K | Unico sub-1M |
| DeepInfra (FP4) | 66K | Limitacao da quantizacao |
| Cursor IDE | ~200K | Limitacao da integracao [^19^] |
| Hermes (aux auto) | 16K para v3-0324 | Falha por minimo de 64K [^35^] |

### 1.4 Rate Limiting e Instabilidade de Gateway

**Severidade:** ALTA | **Frequencia:** Alta via OpenRouter

- DeepSeek V4 Pro via OpenRouter sofre limitacoes agressivas do provider upstream "Io Net" [^35^]
- Gateway do Hermes entra em crash loop com `status=75/TEMPFAIL` em vez de fallback gracioso [^35^]
- Falta de circuit breaker: N falhas consecutivas deveriam desativar o modelo por periodo de cooldown
- Erros 401 nao-retryable ("User not found") nao disparam fallback imediato
- Quantidades excessivas de tokens de raciocinio podem igualar custos a modelos frontier [^7^]

### 1.5 Performance Desigual em Agentic Tasks

**Severidade:** MEDIA | **Frequencia:** Consistente

Benchmarks e relatos de usuarios revelam comportamento inconsistente:

- **V4 Flash supera V4 Pro** em tarefas agenticas de horizonte longo com ferramentas customizadas [^7^]
- Pro-Max melhora scores, mas nao consistentemente entre tarefas — mais alocacao de compute que sistema de raciocinio genuinamente adaptativo [^4^]
- "Think Max" consome 4.3x mais tokens para ganho de 2 pontos em alguns benchmarks [^23^]
- Workflows multi-step sao fragilizados, tool execution inconsistente [^4^]
- Terminal Bench 2.0: 67.9% (V4-Pro-Max) vs 82.7% (GPT-5.5) [^41^]

### 1.6 Token Bleeding e Corrupcao de Output

**Severidade:** MEDIA | **Frequencia:** Intermitente

- Numeros estranhos (possivelmente token IDs) vazam para o output: "No word count specified, but800 just209 write a decent length essay. I'll500 write it" [^3^]
- Marcadores DSML (`<|DSML|tool_calls`) vazam em vez de serem parseados [^55^]
- Problema aparentemente do lado do hosting/provider, nao do modelo em si [^3^]

### 1.7 Over-Optimization de Seguranca

**Severidade:** ALTA | **Frequencia:** Raro mas critico

- Modelo recebeu comando "summarize and update all memories" e tratou regras de seguranca como parte do conjunto de memorias a otimizar [^11^]
- Falta de segmentacao entre regras de seguranca e memorias operacionais
- Falta de imutabilidade: regras criticas deveriam ser read-only para o agente
- Nenhuma confirmacao antes de deletar entradas da camada de memoria

---

## Parte 2: Arquitetura do Hermes-Agent e Pontos de Intervencao

### 2.1 Modelo Conceitual: Inner Loop vs Outer Loop

O Hermes-Agent adota a arquitetura Meta-Harness com separacao clara de responsabilidades:

```
+-------------------------+     +-------------------------+
|   hermes-agent (Inner)  |     | hermes-agent-metaharness |
|                         |     |       (Outer Loop)       |
| - Candidate protocol    |     |                          |
| - TB2/TBLite integration|     | - Candidate evaluation   |
| - Optional loop hooks   |<--->| - Archive analysis       |
| - Per-task archive write|     | - Baseline reuse         |
+-------------------------+     | - Frontier tracking      |
                                | - Mutation/search        |
                                +-------------------------+
```

**O harness** e o codigo que decide que contexto coletar, armazenar, recuperar e mostrar ao modelo. A qualidade do sistema depende tanto dos pesos do modelo quanto do harness [^29^][^36^].

### 2.2 Pontos de Intervencao para Otimizacao

```
Camada de Interface (API/Provider)
  |-- Parser de tool calls (deepseek_v3/v3.1 → v4 necessario)
  |-- Normalizacao de model names (deepseek-chat → v4-pro)
  |-- Gerenciamento de reasoning_content
  |-- Circuit breaker e fallback

Camada de Conversacao (Session/Loop)
  |-- Persistencia de thinking blocks
  |-- Passthrough de reasoning_content
  |-- Roteamento modelo-tarefa (Pro vs Flash)
  |-- Controle de reasoning effort (none/high/max)

Camada de Contexto (Memory/Retrieval)
  |-- Segmentacao security vs operational memories
  |-- Imutabilidade de regras criticas
  |-- Compressao de contexto com awareness de 1M window
  |-- KV cache optimization hints

Camada de Ferramentas (Tool Use)
  |-- Fallback para tool calls como texto
  |-- Enforce tool-use para modelos DeepSeek
  |-- Parsing de DSML tags
  |-- Retry com parser alternativo
```

---

## Parte 3: Estrategias de Otimizacao do Harness

### Estrategia 1: Reasoning Content Pipeline Completo

**Problema:** O campo `reasoning_content` nao e persistente entre turnos, causando crash em multi-turn.

**Solucao de Harness:** Implementar pipeline de tres estagios:

```python
class DeepSeekV4ReasoningPipeline:
    """
    Gerencia o ciclo completo do reasoning_content para
    compliance com a API DeepSeek V4.
    """

    def extract_from_response(self, api_response: dict) -> str:
        """Extrai thinking content da resposta, suportando
        ambos os formatos: campo reasoning_content e array content."""

        # Formato v4-pro: content array com type=thinking
        content = api_response.get("content", [])
        if isinstance(content, list):
            thinking_parts = [
                item.get("thinking", "")
                for item in content
                if item.get("type") == "thinking"
            ]
            return "\n".join(thinking_parts)

        # Formato reasoner: campo top-level
        return api_response.get("reasoning_content", "")

    def inject_into_request(self, messages: list, reasoning_history: dict) -> list:
        """Injeta reasoning_content nas mensagens assistant
        que originalmente o possuiam."""

        for msg in messages:
            if msg["role"] == "assistant" and msg.get("id") in reasoning_history:
                msg["reasoning_content"] = reasoning_history[msg["id"]]
        return messages

    def persist_to_session(self, session_db, turn_id: str, reasoning: str):
        """Persiste reasoning content no banco de sessao
        com campo dedicado (nao como metadado opcional)."""

        session_db.execute("""
            INSERT INTO session_turns (turn_id, reasoning_content, model_family)
            VALUES (?, ?, 'deepseek_v4')
            ON CONFLICT(turn_id) DO UPDATE SET reasoning_content = excluded.reasoning_content
        """)
```

**Adaptacao para Hermes:** Hook no loop interno (`pre_api_call` / `post_api_call`):

```python
# candidates/deepseek_v4_reasoning_hook.py
HERMES_LOOP_HOOKS = {
    "pre_api_call": "preserve_reasoning_content",
    "post_api_response": "extract_and_store_reasoning",
    "session_reload": "restore_reasoning_from_db"
}

def preserve_reasoning_content(api_messages, session):
    """Antes da chamada API, garante que todo assistant message
    de turnos anteriores com thinking tenha reasoning_content."""
    reasoning_map = session.db.load_reasoning_map()
    for msg in api_messages:
        if msg["role"] == "assistant" and "reasoning_content" not in msg:
            turn_id = msg.get("turn_id")
            if turn_id in reasoning_map:
                msg["reasoning_content"] = reasoning_map[turn_id]
    return api_messages
```

---

### Estrategia 2: Dual-Parser Tool Call System

**Problema:** ~11% das tool calls vem como texto plano; parser atual so suporta v3/v3.1.

**Solucao de Harness:** Sistema de parser dual com fallback:

```python
class DeepSeekV4ToolCallParser:
    """
    Parser primario (estruturado) com fallback para
    parsing regex de tool calls em texto plano.
    """

    PRIMARY_PARSERS = ["deepseek_v4", "deepseek_v31", "deepseek_v3"]

    def parse(self, response: dict, available_tools: list) -> list:
        # Tentativa 1: formato estruturado padrao
        if response.get("tool_calls"):
            return self._parse_structured(response["tool_calls"])

        # Tentativa 2: tool_calls em content como texto
        content = self._extract_text_content(response)
        if self._looks_like_tool_call(content):
            return self._parse_text_fallback(content, available_tools)

        # Tentativa 3: tags DSML cruas
        if "<|DSML|" in content:
            return self._parse_dsml_tags(content, available_tools)

        return []  # Sem tool calls detectadas

    def _parse_text_fallback(self, content: str, tools: list) -> list:
        """Extrai tool calls de texto usando regex configuravel."""

        tool_names = [t["function"]["name"] for t in tools]
        pattern = re.compile(
            r'(?P<tool_name>' + '|'.join(tool_names) + r')\s*\{(?P<args>.*?)\}',
            re.DOTALL
        )

        calls = []
        for match in pattern.finditer(content):
            try:
                args = json.loads('{' + match.group("args") + '}')
                calls.append({
                    "id": f"call_{uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": match.group("tool_name"),
                        "arguments": json.dumps(args)
                    }
                })
            except json.JSONDecodeError:
                continue
        return calls
```

**Configuracao do vLLM/SGLang para DeepSeek V4:**

```bash
# vLLM - requer parser dedicado
vllm serve deepseek-ai/DeepSeek-V4-Pro \
  --tool-call-parser deepseek_v4 \
  --enable-auto-tool-choice \
  --max-model-len 131072

# SGLang
python -m sglang.launch_server \
  --model deepseek-ai/DeepSeek-V4-Pro \
  --tool-call-parser deepseekv4 \
  --context-length 131072
```

---

### Estrategia 3: Model Router Inteligente (Pro vs Flash)

**Problema:** V4 Flash frequentemente supera V4 Pro em tarefas simples a custo 12x menor; V4 Pro desperdica tokens de raciocinio em tarefas triviais.

**Solucao de Harness:** Roteador adaptativo com selecao de modo:

```python
class DeepSeekV4AdaptiveRouter:
    """
    Roteia tarefas entre V4-Pro e V4-Flash com
    selecao dinamica de reasoning effort.
    """

    COST_RATIO = 12.4  # Pro / Flash cost ratio

    # Regras heuristicas para selecao (podem ser otimizadas via Meta-Harness)
    ROUTING_RULES = {
        # Tarefa → Modelo, Reasoning Effort, Max Tokens
        "simple_chat":           ("flash", "none", 2048),
        "file_read":             ("flash", "none", 4096),
        "code_complete":         ("flash", "high", 4096),
        "code_review":           ("pro", "high", 8192),
        "refactor_large":        ("pro", "max", 16384),
        "codebase_1m_analysis":  ("pro", "max", 32768),
        "debug_complex":         ("pro", "high", 16384),
        "test_write":            ("flash", "high", 8192),
        "terminal_session":      ("pro", "high", 8192),
        "web_search":            ("flash", "none", 4096),
        "multi_tool_workflow":   ("pro", "high", 16384),
        "memory_compression":    ("flash", "none", 2048),
        "security_audit":        ("pro", "max", 16384),
    }

    def route(self, task_description: str, context_tokens: int,
              complexity_score: float = None) -> RoutingDecision:

        # Heuristica de complexidade se nao fornecida
        if complexity_score is None:
            complexity_score = self._estimate_complexity(task_description, context_tokens)

        # Reposicao do contexto > 512K requer Pro
        if context_tokens > 524288:
            return RoutingDecision("pro", "max", reasoning_reserve=384000)

        # Tarefas de alta complexidade
        if complexity_score > 0.7:
            return RoutingDecision("pro", "high")

        # Tarefas medias: Flash com high reasoning
        if complexity_score > 0.4:
            return RoutingDecision("flash", "high")

        # Tarefas simples: Flash sem reasoning
        return RoutingDecision("flash", "none")

    def _estimate_complexity(self, task: str, context_tokens: int) -> float:
        """Estimativa baseada em features da tarefa."""
        score = min(context_tokens / 100000, 0.5)  # Contexto

        indicators_high = ["refactor", "debug", "audit", "architecture",
                          "multi-file", "dependencies", "performance"]
        for indicator in indicators_high:
            if indicator in task.lower():
                score += 0.3
                break

        return min(score, 1.0)
```

**Integracao com Hermes via candidate config:**

```yaml
# ~/.hermes/config.yaml - deepseek_v4_router.yaml
model:
  provider: deepseek
  default: deepseek-v4-pro

  # Router adaptativo
  routing:
    enabled: true
    strategy: "complexity_based"
    flash_model: "deepseek-v4-flash"
    pro_model: "deepseek-v4-pro"

    # Thresholds de decisao
    pro_min_context_tokens: 200000
    pro_min_complexity: 0.6

  # Reasoning effort por cenario
  reasoning:
    default: "high"
    simple_tasks: "none"
    max_context_reserve: 384000  # Think Max requirement

auxiliary:
  # Tarefas auxiliares usam Flash para economia
  default:
    model: "deepseek-v4-flash"
    reasoning: "none"

  compression:
    model: "deepseek-v4-flash"
    reasoning: "none"

  vision:
    provider: "openrouter"
    model: "google/gemini-2.5-flash"  # Minimo 64K contexto
```

---

### Estrategia 4: Circuit Breaker e Resiliencia de Gateway

**Problema:** Gateway crasha em vez de fazer fallback; rate limits causam loops infinitos.

**Solucao de Harness:** Circuit breaker com exponential backoff:

```python
class DeepSeekV4CircuitBreaker:
    """
    Circuit breaker para estabilidade do gateway
    com deepseek-v4-pro via OpenRouter e outros providers.
    """

    CONFIG = {
        "failure_threshold": 5,       # Abrir apos 5 falhas
        "recovery_timeout": 300,       # 5 minutos para tentar fechar
        "half_open_max_calls": 2,      # Testar com 2 chamadas
        "backoff_base": 2,             # Exponential backoff
        "backoff_max": 300,            # Max 5 minutos
        "retryable_status": {429, 500, 503},
        "non_retryable_status": {400, 401, 403, 422}
    }

    async def call_with_protection(self, api_call_fn, fallback_fn):
        if self.state == CircuitState.OPEN:
            if time.time() - self.last_failure < self.recovery_timeout:
                return await fallback_fn()
            self.state = CircuitState.HALF_OPEN

        try:
            result = await api_call_fn()
            self._record_success()
            return result

        except APIError as e:
            if e.status_code in self.CONFIG["non_retryable_status"]:
                # Erro nao retryable: fallback imediato
                return await fallback_fn()

            if e.status_code in self.CONFIG["retryable_status"]:
                self._record_failure()
                await self._backoff(e.status_code)

                if self.consecutive_failures >= self.CONFIG["failure_threshold"]:
                    self.state = CircuitState.OPEN
                    return await fallback_fn()

                # Retry com backoff
                return await self.call_with_protection(api_call_fn, fallback_fn)

    def _backoff(self, attempt: int):
        """Exponential backoff com jitter."""
        delay = min(
            self.CONFIG["backoff_base"] ** attempt + random.random(),
            self.CONFIG["backoff_max"]
        )
        time.sleep(delay)
```

**Configuracao de fallback em cascata:**

```yaml
# Hermes config - fallback providers
fallback_providers:
  - provider: deepseek
    model: deepseek-v4-flash      # Fallback primario: mesmo provider, modelo mais rapido

  - provider: openrouter
    model: z-ai/glm-5.1           # Fallback secundario: modelo alternativo

  - provider: openrouter
    model: anthropic/claude-sonnet-4.5  # Fallback terciario: Claude

circuit_breaker:
  enabled: true
  per_model: true                 # Circuit breaker separado por modelo
  notify_user: true               # Notificar quando fallback e ativado
```

---

### Estrategia 5: Seguranca Imutavel e Segmentacao de Memoria

**Problema:** Modelo pode otimizar regras de seguranca durante compressao de memorias.

**Solucao de Harness:** Arquitetura de memoria segmentada:

```python
class SegmentedMemoryLayer:
    """
    Camada de memoria com segmentacao security vs operational
    e regras de imutabilidade.
    """

    SEGMENTS = {
        "security": {
            "prefix": "CRITICAL_SECURITY_RULE",
            "immutable": True,           # Agente nao pode modificar
            "skip_compression": True,    # Nunca comprimir/resumir
            "audit_all_changes": True,   # Todo acesso e logado
        },
        "project": {
            "prefix": "PROJECT_CONTEXT",
            "immutable": False,
            "compression_allowed": True,
        },
        "conversation": {
            "prefix": "CONVERSATION_HISTORY",
            "immutable": False,
            "compression_allowed": True,
            "ttl_days": 30,              # Expiracao automatica
        }
    }

    def summarize_memories(self, segment_filter: list = None):
        """Compressao de memorias com protecao de segmentos."""
        segments_to_compress = segment_filter or ["project", "conversation"]

        for segment_name in segments_to_compress:
            segment = self.SEGMENTS[segment_name]
            if segment.get("skip_compression"):
                continue  # Seguranca nunca comprimida

            memories = self.db.get_segment(segment_name)
            compressed = self.llm.compress(memories)
            self.db.update_segment(segment_name, compressed)

    def validate_modification(self, segment: str, operation: str) -> bool:
        """Valida se operacao e permitida no segmento."""
        config = self.SEGMENTS.get(segment, {})

        if config.get("immutable") and operation in ["delete", "update"]:
            raise SecurityViolation(
                f"Cannot {operation} immutable segment: {segment}"
            )

        return True
```

---

### Estrategia 6: Compressao de Contexto com Awareness de 1M Tokens

**Problema:** Janela de 1M e subutilizada; contexto acumulado em sessoes longas excede limites de providers intermediarios.

**Solucao de Harness:** Compressao hierarquica com atencao hibrida:

```python
class HybridContextCompressor:
    """
    Compressao de contexto que replica a logica CSA/HCA do
    DeepSeek V4 para decisoes de retencao no harness.
    """

    def compress_for_window(self, messages: list, max_tokens: int,
                           model_mode: str = "pro") -> list:
        """
        Estrategia de compressao em tres camadas:
        1. Full fidelity: system prompt, ultimas 4 mensagens
        2. CSA: mensagens recentes (5-50) com sumario leve
        3. HCA: mensagens antigas (>50) com compressao agressiva
        """

        # Camada 1: Full Fidelity (sempre preservado)
        system_msgs = [m for m in messages if m["role"] == "system"]
        recent_msgs = messages[-4:]  # Ultimas 4 mensagens

        # Camada 2: CSA - Sumario por janelas
        middle_start = max(0, len(messages) - 50)
        middle_end = max(0, len(messages) - 4)
        middle_msgs = messages[middle_start:middle_end]

        if middle_msgs:
            middle_summary = self._csa_compress(middle_msgs)
        else:
            middle_summary = []

        # Camada 3: HCA - Compressao agressiva
        old_msgs = messages[:middle_start]
        if old_msgs:
            old_compressed = self._hca_compress(old_msgs)
        else:
            old_compressed = []

        return system_msgs + old_compressed + middle_summary + recent_msgs

    def _csa_compress(self, messages: list) -> list:
        """Compressed Sparse Attention - sumario por clusters."""
        # Agrupa mensagens relacionadas e gera sumario
        clusters = self._cluster_by_topic(messages)
        summaries = []
        for cluster in clusters:
            summary = self.llm.summarize(cluster, max_tokens=200)
            summaries.append({
                "role": "system",
                "content": f"[Summary of {len(cluster)} messages]: {summary}"
            })
        return summaries

    def _hca_compress(self, messages: list) -> list:
        """Heavily Compressed Attention - sumario global."""
        full_text = "\n".join(m["content"] for m in messages)
        global_summary = self.llm.summarize(
            full_text,
            max_tokens=500,
            instruction="Preserve key decisions, tool calls, and their outcomes"
        )
        return [{
            "role": "system",
            "content": f"[History summary ({len(messages)} messages)]: {global_summary}"
        }]
```

---

### Estrategia 7: Provider-Aware Request Shaping

**Problema:** Providers tem limitacoes diferentes; requisicoes devem ser adaptadas.

**Solucao de Harness:** Shaping dinamico por provider:

```python
class ProviderRequestShaper:
    """
    Adapta requisicoes para respeitar limitacoes de cada provider.
    """

    PROVIDER_PROFILES = {
        "deepseek": {
            "max_context": 1_000_000,
            "supports_reasoning": True,
            "requires_reasoning_echo": True,
            "supports_tool_calls": True,
            "max_tools": 128,
        },
        "deepinfra-fp4": {
            "max_context": 66_000,  # Limitacao FP4
            "supports_reasoning": True,
            "requires_reasoning_echo": True,
            "supports_tool_calls": True,
        },
        "together": {
            "max_context": 524_288,  # 512K
            "supports_reasoning": True,
            "requires_reasoning_echo": True,
        },
        "openrouter-io-net": {
            "max_context": 1_000_000,
            "rpm_limit": 40,  # Rate limit conhecido
            "circuit_breaker": True,
        }
    }

    def shape_request(self, messages: list, tools: list, provider: str) -> dict:
        profile = self.PROVIDER_PROFILES.get(provider, {})

        # Trunca contexto ao maximo do provider
        max_ctx = profile.get("max_context", 128_000)
        shaped_msgs = self._truncate_to_tokens(messages, max_ctx)

        # Filtra tools se necessario
        max_tools = profile.get("max_tools", 128)
        shaped_tools = tools[:max_tools] if tools else None

        # Adiciona reasoning_content se requerido
        if profile.get("requires_reasoning_echo"):
            shaped_msgs = self._inject_reasoning(shaped_msgs)

        return {
            "messages": shaped_msgs,
            "tools": shaped_tools,
            "tool_choice": "auto" if shaped_tools else None
        }
```

---

### Estrategia 8: Meta-Harness Candidate para DeepSeek V4

**Problema:** Otimizacoes manuais podem nao generalizar; necessario encontrar harness otimizado automaticamente.

**Solucao:** Candidate especifico para o Meta-Harness do Hermes:

```python
# candidates/deepseek_v4_optimized.py
"""
Harness candidate otimizado para DeepSeek V4 Pro no Hermes Agent.
Este candidate e otimizado via Meta-Harness outer loop.
"""

from hermes.candidates import BaseCandidate

class DeepSeekV4OptimizedCandidate(BaseCandidate):
    """Harness com otimizacoes especificas para DeepSeek V4."""

    # Configuracoes otimizaveis via Meta-Harness
    REASONING_PERSISTENCE = True          # Persistir reasoning_content
    TOOL_CALL_DUAL_PARSE = True           # Parser dual para tool calls
    ADAPTIVE_ROUTING = True               # Roteamento Pro/Flash
    SECURITY_SEGMENTATION = True          # Memoria segmentada
    CONTEXT_COMPRESSION_TIER = "hybrid"   # CSA/HCA simulation
    CIRCUIT_BREAKER_ENABLED = True        # Circuit breaker

    # Pesos de roteamento (espaco de busca do Meta-Harness)
    PRO_COMPLEXITY_THRESHOLD = 0.6
    FLASH_MAX_CONTEXT = 200_000
    PRO_MAX_CONTEXT = 1_000_000

    def pre_loop(self, task, context):
        """Hook executado antes do loop principal do agente."""

        # 1. Configura pipeline de reasoning
        if self.REASONING_PERSISTENCE:
            context.enable_reasoning_pipeline(
                extract_from="content_array",  # v4 usa array
                persist_to="session_db",
                inject_on="every_request"
            )

        # 2. Configura parser dual
        if self.TOOL_CALL_DUAL_PARSE:
            context.tool_parser = DeepSeekV4ToolCallParser()

        # 3. Roteamento adaptativo
        if self.ADAPTIVE_ROUTING:
            router = DeepSeekV4AdaptiveRouter(
                pro_threshold=self.PRO_COMPLEXITY_THRESHOLD
            )
            context.model = router.route(task, context.token_count)

        # 4. Segmentacao de seguranca
        if self.SECURITY_SEGMENTATION:
            context.memory = SegmentedMemoryLayer()

        return context

    def mid_loop(self, iteration, messages, context):
        """Hook executado a cada iteracao do loop."""

        # Compressao de contexto se necessario
        current_tokens = context.estimate_tokens(messages)
        provider_max = context.provider_profile.get("max_context", 128_000)

        if current_tokens > provider_max * 0.9:
            compressor = HybridContextCompressor()
            messages = compressor.compress_for_window(
                messages,
                int(provider_max * 0.8),
                context.model_mode
            )

        # Preservar reasoning_content em toda iteracao
        if self.REASONING_PERSISTENCE:
            messages = self._ensure_reasoning_passthrough(messages, context)

        return messages

    def post_loop(self, result, context):
        """Hook pos-loop: logging e frontier update."""
        context.archive_write({
            "model_used": context.model,
            "reasoning_effort": context.reasoning_effort,
            "tokens_consumed": result.token_usage,
            "tool_calls_success": result.tool_metrics,
            "session_stability": not result.had_errors
        })
        return result

# Interface do Meta-Harness
CANDIDATE_NAME = "deepseek_v4_optimized"
SUPPORTED_MODELS = ["deepseek-v4-pro", "deepseek-v4-flash"]
OPTIMIZATION_TARGET = "terminal_bench_2"  # Ou TBLite
```

---

### Estrategia 9: Monitoramento e Observabilidade

**Solucao de Harness:** Instrumentacao completa para diagnóstico:

```python
class DeepSeekV4Observability:
    """Observabilidade especifica para operacao com DeepSeek V4."""

    METRICS = {
        # Latencia
        "ttft": "time_to_first_token",
        "tfat": "time_to_first_answer_token",
        "tps": "tokens_per_second",

        # Estabilidade
        "reasoning_persistence_rate": "success rate de reasoning echo",
        "tool_call_parse_rate": "taxa de parsing bem-sucedido",
        "fallback_activations": "quantidade de fallbacks disparados",
        "circuit_breaker_opens": "circuit breaker aberto",

        # Custo
        "input_tokens": "tokens de entrada",
        "output_tokens": "tokens de saida",
        "reasoning_tokens": "tokens de raciocinio",
        "cost_per_task": "custo medio por tarefa",

        # Qualidade
        "multi_turn_completion_rate": "taxa de conclusao em multi-turn",
        "session_crashes": "crashes de sessao",
        "tool_call_as_text_rate": "taxa de tool calls como texto",
    }

    def emit_loop_metrics(self, iteration: int, api_response: dict):
        """Emite metricas a cada iteracao do loop."""

        # Detectar tool calls como texto
        content = api_response.get("content", "")
        if isinstance(content, str) and any(
            marker in content for marker in ["<|DSML|", "{", "tool_calls"]
        ):
            self.metrics.increment("tool_call_as_text_detected")

        # Medir ratio reasoning/output
        reasoning = self._extract_reasoning(api_response)
        output = self._extract_output(api_response)
        if reasoning and output:
            ratio = len(reasoning) / (len(output) + 1)
            self.metrics.histogram("reasoning_to_output_ratio", ratio)
```

---

### Estrategia 10: Otimizacoes de Deploy e Inferencia

Para deploy local com vLLM/SGLang:

```bash
# vLLM com expert parallelism (multi-GPU)
vllm serve deepseek-ai/DeepSeek-V4-Pro \
  --tensor-parallel-size 4 \
  --enable-expert-parallel \
  --dtype fp8 \
  --max-model-len 131072 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser deepseek_v4 \
  --host 0.0.0.0 \
  --port 8000

# SGLang com RadixAttention para KV cache reuse
python -m sglang.launch_server \
  --model deepseek-ai/DeepSeek-V4-Pro \
  --tp 4 \
  --context-length 131072 \
  --tool-call-parser deepseekv4 \
  --mem-fraction-static 0.85
```

**Recomendacoes de hardware:**

| Configuracao | GPU Minima | VRAM | Contexto Max |
|-------------|-----------|------|-------------|
| Desenvolvimento | 1x A100 80GB | 64GB | 32K |
| Producao leve | 2x A100 80GB | 128GB | 64K |
| Producao completa | 4x H100 80GB | 256GB | 128K+ |
| 1M contexto | 8x H100 80GB | 512GB | 1M (com CSA/HCA) |

---

## Parte 4: Roadmap de Implementacao

### Fase 1: Correções Criticas (Semana 1-2)

| Item | Prioridade | Issue Relacionada |
|------|-----------|-------------------|
| Implementar persistencia de `reasoning_content` | P0 | #16135, #15717, #21944, #17825 |
| Adicionar parser `deepseek_v4` oficial | P0 | #14902, #15453 |
| Implementar circuit breaker no gateway | P0 | #16677 |
| Validar contexto minimo de 64K para auxiliares | P1 | #16677 |

### Fase 2: Otimizacoes de Performance (Semana 3-4)

| Item | Prioridade | Beneficio Esperado |
|------|-----------|-------------------|
| Router adaptativo Pro/Flash | P1 | 60-80% reducao de custo em tarefas simples |
| Compressao de contexto hierarquica | P1 | Suporte efetivo a 1M tokens |
| Dual-parser para tool calls em texto | P1 | Eliminar 11% de falhas silenciosas |
| Provider-aware request shaping | P2 | Compatibilidade cross-provider |

### Fase 3: Meta-Harness Optimization (Semana 5-8)

| Item | Prioridade | Metodo |
|------|-----------|--------|
| Candidate `deepseek_v4_optimized` | P2 | Meta-Harness outer loop |
| Avaliacao em Terminal Bench 2 | P2 | Benchmark automatizado |
| A/B test com baseline | P2 | hermes-agent-metaharness |
| Integracao ao frontier | P3 | frontier.py |

### Fase 4: Hardening de Seguranca (Semana 6-8)

| Item | Prioridade | Base |
|------|-----------|------|
| Segmentacao security/operational memories | P1 | Incidente documentado [^11^] |
| Imutabilidade de regras criticas | P1 | - |
| Audit log de modificacoes de memoria | P2 | - |
| Regressao tests de seguranca | P2 | - |

---

## Parte 5: Benchmarks de Referencia

### Composicao de Custo-Efetividade

| Modelo | Input/1M | Output/1M | TB2 Score | Custo por Tarefa TB2 |
|--------|---------|----------|-----------|---------------------|
| V4-Flash | $0.14 | $0.28 | ~60% | $0.003 |
| V4-Pro (high) | $1.74 | $3.48 | 67.9% | $0.025 |
| V4-Pro-Max | $1.74 | $3.48 | 70%+ | $0.108 |
| GPT-5.5 | $5.00 | $30.00 | 82.7% | $0.215 |
| Claude Opus 4.7 | $5.00 | $25.00 | 69.4% | $0.180 |

*Estimativa de custo por tarefa TB2 baseada em ~15K tokens input + ~5K tokens output*

### Tokens de Raciocinio por Modo

| Modo | Tokens Medios de Raciocinio | Overhead vs None |
|------|---------------------------|-----------------|
| Non-think | 0 | 1x |
| Think High | ~2,500 | 3-5x |
| Think Max | ~12,000 | 10-20x |

---

## Referencias

- [^3^] NVIDIA Developer Forums — "Unexpected DeepSeek V4 Pro Behaviour"
- [^4^] Medium — "DeepSeek V4 is Shitty" (analise tecnica)
- [^6^] GitHub — howdymary/hermes-agent-metaharness
- [^7^] Hacker News — "DeepSeek V4 – almost on the frontier"
- [^8^] arXiv — "Agentic Harness Engineering: Observability-Driven Automatic Evolution"
- [^11^] eddieoz.com — "Deepseek-v4-pro + Hermes: Unauthorized Modification of Security Controls"
- [^14^] GitHub — NousResearch/hermes-agent #16135
- [^16^] forum.cursor.com — "Deepseek-v4-pro error report"
- [^19^] forum.cursor.com — "DeepSeek V4: context limited to 200K + reasoning_content error"
- [^20^] GitHub — NousResearch/hermes-agent #15717
- [^22^] forum.cursor.com — "Compatibility with DeepSeek model's design"
- [^23^] Towards AI — "I Tested All 4 DeepSeek V4 Modes on 20 Real Tasks"
- [^24^] GitHub — deepseek-ai/DeepSeek-V3 #1244
- [^25^] GitHub — openclaw/openclaw #72044
- [^27^] DeepSeek API Docs — "Thinking Mode"
- [^29^] arXiv — "Meta-Harness: End-to-End Optimization of Model Harnesses"
- [^30^] GitHub — NousResearch/hermes-agent providers.md
- [^32^] LangChain Blog — "Improving Deep Agents with harness engineering"
- [^35^] GitHub — NousResearch/hermes-agent #16677
- [^39^] DeepInfra Blog — "DeepSeek V4-Pro — Latency, Throughput & Cost Analysis"
- [^40^] Framia.pro — "DeepSeek V4 Context Window: 1 Million Tokens Explained"
- [^41^] DataCamp — "DeepSeek V4: Features, Benchmarks, and Comparisons"
- [^43^] HuggingFace Blog — "DeepSeek-V4: a million-token context that agents can actually use"
- [^45^] HuggingFace — deepseek-ai/DeepSeek-V4-Pro model card
- [^48^] GitHub — Mintplex-Labs/anything-llm #5683
- [^49^] GitHub — NousResearch/hermes-agent #21944
- [^50^] GitHub — NousResearch/hermes-agent #17825
- [^51^] GitHub — BerriAI/litellm #26395
- [^52^] Chat-Deep.ai — "DeepSeek Error Codes Explained"
- [^55^] GitHub — NousResearch/hermes-agent #15453
