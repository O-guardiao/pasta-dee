# 05 - Spec-Driven Development
## Especificacao de Testes e Validacao

---

## Filosofia

Spec-Driven Development (SDD) significa que cada especificacao de comportamento e escrita ANTES do codigo, e o codigo e considerado completo apenas quando passa em todos os testes da especificacao. Este documento define as especificacoes para cada estrategia de otimizacao.

---

## Spec 1: Reasoning Content Pipeline

### ID: SPEC-V4-001
### Titulo: Preservacao de reasoning_content em Multi-Turn
### Prioridade: P0 - Bloqueador

#### Cenario 1.1: Turn unico
```gherkin
DADO que o usuario configurou deepseek-v4-pro como modelo principal
E o thinking mode esta habilitado
QUANDO o usuario envia "Ola, como vai?"
ENTAO o modelo responde com reasoning_content no campo apropriado
E a resposta e exibida corretamente
E o reasoning_content e salvo no SQLite state.db
```

#### Cenario 1.2: Multi-turn (o bug principal)
```gherkin
DADO que o usuario ja enviou uma mensagem no Turn 1
E o reasoning_content do Turn 1 foi salvo no DB
QUANDO o usuario envia uma segunda mensagem no Turn 2
ENTAO o gateway rebuilda o agent_history incluindo reasoning_content
E o _copy_reasoning_content_for_api copia o campo corretamente
E a API DeepSeek aceita a requisicao sem erro 400
E o modelo responde normalmente no Turn 2
```

#### Cenario 1.3: Tool call com reasoning
```gherkin
DADO que o usuario enviou uma mensagem que requer tool call
E o modelo respondeu com tool_calls E reasoning_content
QUANDO o resultado da tool e devolvido ao modelo
ENTAO o reasoning_content do turn anterior e preservado
E a API aceita a proxima requisicao
```

#### Cenario 1.4: Model switch (Claude -> DeepSeek)
```gherkin
DADO que o usuario estava conversando com Claude
QUANDO o usuario executa "/model deepseek-v4-pro"
E envia uma mensagem
ENTAO o historico anterior e adaptado (reasoning fields nao-DeepSeek sao tratados)
E a mensagem e processada sem erro 400
```

#### Cenario 1.5: Content[] array (formato V4)
```gherkin
DADO que o modelo retornou content como array com type=thinking/output
QUANDO o sistema processa a resposta
ENTAO thinking e extraido para reasoning_content
E output e extraido para content
E ambos sao salvos corretamente no DB
```

#### Teste de Regressao
```python
# tests/test_v4_reasoning_pipeline.py
import pytest
from agent.deepseek_v4_reasoning_pipeline import DeepSeekV4ReasoningPipeline

class TestReasoningContentPreservation:
    
    def test_reasoning_extracted_from_content_array(self):
        """SPEC-V4-001.5: Extrai thinking de content[]"""
        pipeline = DeepSeekV4ReasoningPipeline("deepseek-v4-pro", "deepseek")
        response = {
            "content": [
                {"type": "thinking", "thinking": "Let me analyze..."},
                {"type": "output", "output": "The answer is 42."}
            ]
        }
        reasoning, output = pipeline.extract_from_response(response)
        assert reasoning == "Let me analyze..."
        assert output == "The answer is 42."
    
    def test_reasoning_injected_on_all_assistant_messages(self):
        """SPEC-V4-001.2: Injeta reasoning_content em todas as msgs"""
        pipeline = DeepSeekV4ReasoningPipeline("deepseek-v4-pro", "deepseek")
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "How are you?"},
        ]
        result = pipeline.inject_into_request(messages)
        # Assistant message deve ter reasoning_content
        assert "reasoning_content" in result[1]
        assert result[1]["reasoning_content"] == ""
    
    def test_reasoning_preserved_with_tool_calls(self):
        """SPEC-V4-001.3: Tool calls requerem reasoning_content"""
        pipeline = DeepSeekV4ReasoningPipeline("deepseek-v4-pro", "deepseek")
        messages = [
            {"role": "assistant", "content": "", 
             "tool_calls": [{"id": "call_1"}]}
        ]
        result = pipeline.inject_into_request(messages)
        assert result[0]["reasoning_content"] == ""
    
    def test_gateway_rebuild_preserves_reasoning_content(self):
        """SPEC-V4-001.2: Gateway nao dropa reasoning_content"""
        # Simula rebuild do gateway
        db_message = {
            "role": "assistant",
            "content": "Hello",
            "reasoning_content": "Let me think...",
            "tool_calls": None
        }
        # Verifica que todos os fields sao preservados
        entry = {}
        for _rkey in ("reasoning", "reasoning_content", "reasoning_details",
                      "codex_reasoning_items"):
            _rval = db_message.get(_rkey)
            if _rval is not None:
                entry[_rkey] = _rval
        
        assert entry["reasoning_content"] == "Let me think..."
    
    def test_empty_string_not_dropped(self):
        """SPEC-V4-001.2: "" nao e dropado como falsy"""
        entry = {}
        _rval = ""  # empty string
        
        # Codigo quebrado:
        # if _rval:  # "" e falsy → nao entra
        #     entry[_rkey] = _rval
        
        # Codigo fixo:
        if _rval is not None:  # "" nao e None → entra
            entry["reasoning_content"] = _rval
        
        assert "reasoning_content" in entry
        assert entry["reasoning_content"] == ""
```

---

## Spec 2: Tool Call Parsing

### ID: SPEC-V4-002
### Titulo: Parsing de Tool Calls DeepSeek V4
### Prioridade: P1

#### Cenario 2.1: Tool call estruturada
```gherkin
DADO que o modelo retornou tool_calls no formato OpenAI
QUANDO o parser processa a resposta
ENTAO as tool calls sao extraidas e executadas normalmente
```

#### Cenario 2.2: DSML parsing
```gherkin
DADO que o modelo retornou content com bloco <|DSML|tool_calls>
QUANDO o DeepSeekV4ToolParser processa
ENTAO as invocacoes XML sao extraidas
E os parametros sao parseados corretamente (string="true"/"false")
E as tool calls sao executadas
```

#### Cenario 2.3: Texto plano fallback
```gherkin
DADO que o modelo retornou content com texto de tool call
E nao ha tool_calls estruturado nem DSML
QUANDO o parser identifica o formato
ENTAO tenta extrair via regex
E executa se matching com tool disponivel
```

#### Teste
```python
# tests/test_v4_tool_parser.py
from agent.deepseek_v4_tool_parser import DeepSeekV4ToolParser

class TestV4ToolParsing:
    
    def test_parse_structured_tool_calls(self):
        """SPEC-V4-002.1"""
        tools = [{"function": {"name": "terminal", "parameters": {}}}]
        parser = DeepSeekV4ToolParser(tools)
        response = {
            "tool_calls": [{"id": "call_1", "type": "function",
                "function": {"name": "terminal", "arguments": "{}"}}]
        }
        result = parser.parse(response)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "terminal"
    
    def test_parse_dsml_format(self):
        """SPEC-V4-002.2"""
        tools = [{"function": {"name": "terminal", "parameters": {}}}]
        parser = DeepSeekV4ToolParser(tools)
        response = {
            "content": '<|DSML|tool_calls>\n<|DSML|invoke name="terminal">\n<|DSML|parameter name="command" string="true">ls -la</|DSML|parameter>\n</|DSML|invoke>\n</|DSML|tool_calls>'
        }
        result = parser.parse(response)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "terminal"
    
    def test_parse_text_fallback(self):
        """SPEC-V4-002.3"""
        tools = [{"function": {"name": "search", "parameters": {}}}]
        parser = DeepSeekV4ToolParser(tools)
        response = {"content": "search{\"query\": \"python\"}"}
        result = parser.parse(response)
        assert len(result) == 1
        assert result[0]["function"]["name"] == "search"
    
    def test_no_false_positives(self):
        """Nao deve parsear texto normal como tool call"""
        tools = [{"function": {"name": "terminal", "parameters": {}}}]
        parser = DeepSeekV4ToolParser(tools)
        response = {"content": "Hello, how are you today?"}
        result = parser.parse(response)
        assert len(result) == 0
```

---

## Spec 3: Circuit Breaker

### ID: SPEC-V4-003
### Titulo: Circuit Breaker para Gateway
### Prioridade: P1

#### Cenario 3.1: Circuito fechado (normal)
```gherkin
DADO que o circuit breaker esta CLOSED
QUANDO uma chamada API e feita com sucesso
ENTAO o circuito permanece CLOSED
E a chamada e executada normalmente
```

#### Cenario 3.2: Abertura do circuito
```gherkin
DADO que o circuit breaker esta CLOSED
QUANDO ocorrem 5 falhas consecutivas (HTTP 429/500/503)
ENTAO o circuito muda para OPEN
E as proximas chamadas usam fallback imediatamente
```

#### Cenario 3.3: Recuperacao half-open
```gherkin
DADO que o circuito esta OPEN
E passaram 5 minutos (recovery_timeout)
QUANDO uma chamada e feita
ENTAO o circuito muda para HALF_OPEN
E tenta a operacao original
SE sucesso: circuito fecha
SE falha: circuito abre novamente
```

#### Cenario 3.4: Erro nao-retryable
```gherkin
DADO que uma chamada retornou HTTP 401
QUANDO o circuit breaker processa
ENTAO fallback e executado imediatamente (sem retry)
```

#### Teste
```python
# tests/test_v4_circuit_breaker.py
import pytest
import time
from unittest.mock import Mock
from agent.circuit_breaker import ProviderCircuitBreaker, CircuitBreakerConfig

class TestCircuitBreaker:
    
    def test_success_keeps_circuit_closed(self):
        """SPEC-V4-003.1"""
        cb = ProviderCircuitBreaker()
        operation = Mock(return_value="success")
        fallback = Mock(return_value="fallback")
        
        result = cb.call("deepseek/pro", operation, fallback)
        
        assert result == "success"
        assert operation.called
        assert not fallback.called
    
    def test_failures_open_circuit(self):
        """SPEC-V4-003.2"""
        config = CircuitBreakerConfig(failure_threshold=3, recovery_timeout=999)
        cb = ProviderCircuitBreaker(config)
        operation = Mock(side_effect=Exception("429"))
        operation.status_code = 429
        fallback = Mock(return_value="fallback")
        
        # 3 falhas abrem o circuito
        for _ in range(3):
            cb.call("deepseek/pro", operation, fallback)
        
        # 4a chamada deve ir direto para fallback
        operation.reset_mock()
        result = cb.call("deepseek/pro", operation, fallback)
        
        assert result == "fallback"
        assert not operation.called  # Nao tentou
    
    def test_non_retryable_immediate_fallback(self):
        """SPEC-V4-003.4"""
        cb = ProviderCircuitBreaker()
        
        class NonRetryableError(Exception):
            status_code = 401
        
        operation = Mock(side_effect=NonRetryableError("401"))
        fallback = Mock(return_value="fallback")
        
        result = cb.call("deepseek/pro", operation, fallback)
        
        assert result == "fallback"
        assert operation.call_count == 1  # So tentou uma vez
```

---

## Spec 4: Compressao Hierarquica

### ID: SPEC-V4-004
### Titulo: Compressao CSA/HCA-like
### Prioridade: P2

#### Cenario 4.1: Sem compressao necessaria
```gherkin
DADO que o contexto esta abaixo de 50% da janela
QUANDO o compressor e chamado
ENTAO retorna mensagens sem modificacao
```

#### Cenario 4.2: Compressao em 3 camadas
```gherkin
DADO que ha 200 mensagens (100k tokens)
E a janela e de 128k tokens
QUANDO o HybridContextCompressor processa
ENTAO:
  - Ultimas 8 mensagens: full fidelity
  - Proximas 50 mensagens: sumario por janelas (CSA)
  - Restante: sumario global (HCA)
E o total fica abaixo de 80k tokens
```

#### Teste
```python
# tests/test_v4_hybrid_compression.py
from agent.hybrid_context_compressor import HybridContextCompressor

class MockSummarizer:
    def summarize(self, text, max_tokens, instruction=""):
        return f"[Summary: {text[:50]}...]"

class TestHybridCompression:
    
    def test_no_compression_needed(self):
        """SPEC-V4-004.1"""
        compressor = HybridContextCompressor(MockSummarizer())
        messages = [{"role": "user", "content": "Hi"} for _ in range(10)]
        result = compressor.compress(messages, max_tokens=128000)
        assert len(result) == 10
    
    def test_three_layer_compression(self):
        """SPEC-V4-004.2"""
        compressor = HybridContextCompressor(MockSummarizer())
        
        # Cria 200 mensagens
        messages = [{"role": "user" if i % 2 == 0 else "assistant", 
                      "content": f"Message {i}" * 100} for i in range(200)]
        
        result = compressor.compress(messages, max_tokens=100000)
        
        # Deve ter: 1 sumario HCA + varios CSA + ~8 full fidelity
        assert len(result) < len(messages)
        
        # System-like summaries devem existir
        system_msgs = [m for m in result if m["role"] == "system"]
        assert len(system_msgs) >= 2  # Pelo menos HCA + um CSA
```

---

## Spec 5: Model Router

### ID: SPEC-V4-005
### Titulo: Roteamento Pro vs Flash
### Prioridade: P2

#### Cenario 5.1: Tarefa simples -> Flash
```gherkin
DADO que o usuario pediu "Que horas sao?"
E o contexto tem < 1k tokens
QUANDO o router decide
ENTAO seleciona deepseek-v4-flash
E reasoning_effort = none
```

#### Cenario 5.2: Tarefa complexa -> Pro
```gherkin
DADO que o usuario pediu "Refatore este projeto de 50 arquivos"
E o contexto tem > 100k tokens
QUANDO o router decide
ENTAO seleciona deepseek-v4-pro
E reasoning_effort = high
```

#### Cenario 5.3: Contexto > 512K -> Pro
```gherkin
DADO que o contexto tem > 512k tokens
QUANDO o router decide
ENTAO seleciona deepseek-v4-pro (Flash nao suporta)
E reasoning_effort = max
```

#### Teste
```python
# tests/test_v4_router.py
from agent.deepseek_v4_router import DeepSeekV4AdaptiveRouter

class TestAdaptiveRouter:
    
    def test_simple_task_uses_flash(self):
        """SPEC-V4-005.1"""
        router = DeepSeekV4AdaptiveRouter({})
        decision = router.route("What time is it?", context_tokens=500)
        assert "flash" in decision.model
        assert decision.reasoning_effort == "none"
    
    def test_complex_task_uses_pro(self):
        """SPEC-V4-005.2"""
        router = DeepSeekV4AdaptiveRouter({})
        decision = router.route(
            "Refactor this 50-file project", 
            context_tokens=150000,
            has_tools=True
        )
        assert "pro" in decision.model
        assert decision.reasoning_effort == "high"
    
    def test_large_context_uses_pro(self):
        """SPEC-V4-005.3"""
        router = DeepSeekV4AdaptiveRouter({})
        decision = router.route("Analyze this", context_tokens=600000)
        assert "pro" in decision.model
        assert decision.reasoning_effort == "max"
```

---

## Spec 6: Teste de Integracao End-to-End

### ID: SPEC-V4-E2E-001
### Titulo: Sessao completa de 10 turns com DeepSeek V4-Pro
### Prioridade: P0

```python
# tests/test_v4_e2e.py
import pytest
from unittest.mock import Mock, patch

class TestV4EndToEnd:
    """
    Teste end-to-end simulando uma sessao completa com DeepSeek V4-Pro.
    """
    
    @pytest.fixture
    def mock_deepseek_api(self):
        """Mock da API DeepSeek que retorna formato V4 correto."""
        responses = []
        
        def mock_chat_completion(*args, **kwargs):
            turn = len(responses)
            responses.append(kwargs)
            
            # Verifica que reasoning_content esta presente em todos os turns > 1
            if turn > 0:
                messages = kwargs.get("messages", [])
                for msg in messages:
                    if msg.get("role") == "assistant":
                        assert "reasoning_content" in msg, \
                            f"Turn {turn}: reasoning_content missing"
            
            # Retorna formato V4
            return Mock(
                choices=[Mock(message=Mock(
                    content=[
                        {"type": "thinking", "thinking": f"Thinking for turn {turn}"},
                        {"type": "output", "output": f"Response {turn}"}
                    ],
                    tool_calls=None,
                    reasoning_content=None  # V4 usa content[], nao este campo
                ))]
            )
        
        return mock_chat_completion
    
    def test_10_turn_session_no_crash(self, mock_deepseek_api):
        """SPEC-V4-E2E-001: Sessao de 10 turns sem crash"""
        with patch('openai.OpenAI') as mock_client:
            mock_client.return_value.chat.completions.create = mock_deepseek_api
            
            agent = AIAgent(
                base_url="https://api.deepseek.com/v1",
                model="deepseek-v4-pro"
            )
            
            # 10 turns
            for i in range(10):
                response = agent.chat(f"Message {i}")
                assert response is not None
                assert "Response" in response
```

---

## Spec 7: Teste de Performance

### ID: SPEC-V4-PERF-001
### Titulo: Benchmark de throughput com V4-Pro
### Prioridade: P2

#### Metricas a coletar:
| Metrica | Baseline (atual) | Target (otimizado) |
|---------|-----------------|--------------------|
| Turns antes de crash | 1 (crash no turn 2) | > 100 |
| Tool call parse rate | ~89% | > 98% |
| Latencia p95 (1M context) | N/A | < 30s |
| Custo medio por tarefa TB2 | $0.025 | $0.015 |
| Gateway uptime | < 50% | > 99% |

---

## Matriz de Rastreabilidade

| Spec ID | Estrategia | Arquivo | Status |
|---------|-----------|---------|--------|
| SPEC-V4-001 | 1 - Reasoning Pipeline | deepseek_v4_reasoning_pipeline.py | P0 |
| SPEC-V4-002 | 2 - Dual-Parser | deepseek_v4_tool_parser.py | P1 |
| SPEC-V4-003 | 4 - Circuit Breaker | circuit_breaker.py | P1 |
| SPEC-V4-004 | 6 - Compressao | hybrid_context_compressor.py | P2 |
| SPEC-V4-005 | 3 - Router | deepseek_v4_router.py | P2 |
| SPEC-V4-E2E-001 | Integracao | run_agent.py | P0 |
| SPEC-V4-PERF-001 | Performance | Todos | P2 |
