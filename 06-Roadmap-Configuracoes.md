# 06 - Roadmap de Implementacao e Configuracoes
## Plano de Deploy e Operacao

---

## Roadmap de 4 Fases

### Fase 1: Correcoes Criticas (Semana 1-2)
**Objetivo:** Eliminar crashes HTTP 400 e fazer V4-Pro funcionar em multi-turn.

| Dia | Tarefa | Arquivo | Estimativa |
|-----|--------|---------|------------|
| 1 | Fix gateway/run.py - adicionar reasoning_content | `gateway/run.py` | 30 min |
| 1 | Fix `if _rval:` → `if _rval is not None` | `gateway/run.py` | 15 min |
| 1 | Fix _copy_reasoning_content_for_api - detect DeepSeek | `run_agent.py` | 1h |
| 2 | Criar deepseek_v4_reasoning_pipeline.py | `agent/deepseek_v4_reasoning_pipeline.py` | 3h |
| 2 | Integrar pipeline ao _prepare_api_call | `run_agent.py` | 1h |
| 3 | Fix _build_assistant_message - extrair content[] | `run_agent.py` | 2h |
| 3 | Fix chat_completions.py - thinking.type | `agent/transports/chat_completions.py` | 1h |
| 4-5 | Testes SPEC-V4-001 e SPEC-V4-E2E-001 | `tests/` | 4h |

**Entregavel:** V4-Pro funcional em multi-turn sem crashes.

---

### Fase 2: Otimizacoes de Performance (Semana 3-4)
**Objetivo:** Melhorar parsing de tool calls, estabilidade do gateway, e routing.

| Dia | Tarefa | Arquivo | Estimativa |
|-----|--------|---------|------------|
| 8 | Criar deepseek_v4_tool_parser.py | `agent/deepseek_v4_tool_parser.py` | 4h |
| 9 | Integrar parser ao model_tools.py | `model_tools.py` | 2h |
| 10 | Criar circuit_breaker.py | `agent/circuit_breaker.py` | 3h |
| 11 | Integrar circuit breaker ao gateway | `gateway/run.py` | 2h |
| 12 | Criar deepseek_v4_router.py | `agent/deepseek_v4_router.py` | 3h |
| 13 | Testes SPEC-V4-002 e SPEC-V4-003 | `tests/` | 3h |

**Entregavel:** Tool calls >98% parse rate, gateway >99% uptime.

---

### Fase 3: Otimizacoes Avancadas (Semana 5-6)
**Objetivo:** Aproveitar 1M context, melhorar compressao, seguranca.

| Dia | Tarefa | Arquivo | Estimativa |
|-----|--------|---------|------------|
| 15-16 | Criar hybrid_context_compressor.py | `agent/hybrid_context_compressor.py` | 6h |
| 17 | Integrar ao context_compressor | `agent/context_compressor.py` | 2h |
| 18 | Criar segmented_memory.py | `agent/segmented_memory.py` | 4h |
| 19 | Criar interleaved_thinking.py | `agent/interleaved_thinking.py` | 3h |
| 20-21 | Criar provider_request_shaper.py | `agent/provider_request_shaper.py` | 4h |
| 22 | Testes SPEC-V4-004 e SPEC-V4-005 | `tests/` | 3h |

**Entregavel:** Compressao hierarquica funcional, contexto >512K utilizavel.

---

### Fase 4: Polimento (Semana 7-8)
**Objetivo:** Observabilidade, Quick Instructions, documentacao.

| Dia | Tarefa | Arquivo | Estimativa |
|-----|--------|---------|------------|
| 24 | Criar deepseek_v4_observability.py | `agent/deepseek_v4_observability.py` | 3h |
| 25 | Criar quick_instructions.py | `agent/quick_instructions.py` | 2h |
| 26 | Fix prompt_builder.py - Think Max | `agent/prompt_builder.py` | 1h |
| 27 | Documentacao e testes finais | `docs/`, `tests/` | 4h |
| 28 | Benchmark de performance | `tests/test_v4_perf.py` | 4h |

**Entregavel:** Sistema completo com observabilidade e documentacao.

---

## Configuracao de Deploy

### Pre-requisitos

```bash
# Python 3.11+
python --version  # >= 3.11

# Dependencias
pip install openai>=2.32  # Cliente OpenAI-compatible
pip install anthropic     # Para fallback Claude

# Hermes-Agent (versao minima)
git clone https://github.com/NousResearch/hermes-agent.git
cd hermes-agent
git checkout main  # ou tag especifica
```

### Configuracao do Ambiente

```bash
# ~/.hermes/config.yaml
# Backup da configuracao existente
cp ~/.hermes/config.yaml ~/.hermes/config.yaml.bak

# Aplicar nova configuracao (ver secao abaixo)
```

### Configuracao Completa

```yaml
# ~/.hermes/config.yaml - DeepSeek V4-Pro Otimizado
version: "2.0"

# ============================================
# MODELO PRINCIPAL
# ============================================
model:
  default: deepseek-v4-pro
  provider: deepseek
  base_url: https://api.deepseek.com/v1
  api_key: ${DEEPSEEK_API_KEY}  # Set via env var

  # Estrategia 3: Router Adaptativo Pro/Flash
  routing:
    enabled: true
    strategy: "complexity_based"
    flash_model: "deepseek-v4-flash"
    pro_model: "deepseek-v4-pro"
    # Thresholds de decisao
    pro_min_context_tokens: 200000
    pro_min_complexity: 0.6

  # Estrategia 1: Reasoning Pipeline
  reasoning:
    default: "high"
    simple_tasks: "none"
    max_context_reserve: 384000  # Think Max requirement
    
# ============================================
# CIRCUIT BREAKER (Estrategia 4)
# ============================================
circuit_breaker:
  enabled: true
  per_model: true
  failure_threshold: 5
  recovery_timeout: 300  # 5 minutos
  half_open_max_calls: 2
  backoff_base: 2.0
  backoff_max: 300.0

# ============================================
# FALLBACK PROVIDERS
# ============================================
fallback_providers:
  - provider: openrouter
    model: z-ai/glm-5.1
    priority: 1
  - provider: openrouter
    model: anthropic/claude-sonnet-4.5
    priority: 2

# ============================================
# PROVIDER PROFILES (Estrategia 7)
# ============================================
provider_profiles:
  deepseek:
    max_context: 1000000
    supports_reasoning: true
    requires_reasoning_echo: true
    thinking_param: "thinking"
    supports_tool_calls: true
    max_tools: 128
  
  deepinfra-fp4:
    max_context: 66000
    supports_reasoning: true
    requires_reasoning_echo: true
  
  together:
    max_context: 524288
    supports_reasoning: true
    requires_reasoning_echo: true
  
  openrouter:
    max_context: 1000000
    rpm_limit: 40
    circuit_breaker: true
  
  fireworks:
    max_context: 1000000
    supports_tool_calls: true
  
  novita:
    max_context: 1000000

# ============================================
# COMPRESSAO DE CONTEXTO (Estrategia 6)
# ============================================
context:
  engine: "hybrid_v4"  # HybridContextCompressor para V4
  fallback_engine: "compressor"  # Fallback padrao
  
  # Thresholds
  compression_threshold: 0.5  # 50% da janela
  gateway_hygiene_threshold: 0.85  # 85% (safety net)
  
  # Parametros do Hybrid Compressor
  full_fidelity_count: 8      # Camada 1: ultimas N mensagens
  csa_window_size: 50         # Camada 2: proximas N mensagens
  hca_compress_ratio: 8       # Camada 3: compressao agressiva
  
  # Max tokens para sumarios
  csa_summary_tokens: 100     # Por janela
  hca_summary_tokens: 300     # Global

# ============================================
# MEMORIA SEGMENTADA (Estrategia 5)
# ============================================
memory:
  segmentation:
    enabled: true
    immutable_segments:
      - security
      - system
    compressible_segments:
      - project
      - conversation
    audit_segments:
      - security
      - system
  
  # TTL por segmento
  ttl:
    conversation: 30  # dias
    project: null     # sem TTL

# ============================================
# QUICK INSTRUCTIONS (Estrategia 8)
# ============================================
quick_instructions:
  enabled: true
  auto_detect_tasks: true
  
  # Tarefas habilitadas
  tasks:
    - action      # Web search detection
    - title       # Conversation title
    - query       # Search query generation
    - authority   # Authority classification
    - domain      # Domain identification

# ============================================
# INTERLEAVED THINKING (Estrategia 10)
# ============================================
interleaved_thinking:
  mode: auto  # auto | always | never
  
  # Em modo auto: preserva thinking se houver tool calls na sessao
  auto_detect_tools: true
  
  # Max turns de thinking history
  max_thinking_history: 50

# ============================================
# OBSERVABILIDADE (Estrategia 9)
# ============================================
observability:
  enabled: true
  
  # Logging
  log_metrics: true
  log_path: "~/.hermes/logs/v4_metrics.jsonl"
  log_level: "INFO"
  
  # Metricas coletadas
  metrics:
    - latency
    - token_usage
    - reasoning_ratio
    - tool_call_parse_rate
    - cost_per_task
    - error_rate_by_status
    - circuit_breaker_state
  
  # Alertas
  alerts:
    error_rate_threshold: 0.1  # 10% error rate
    latency_p95_threshold: 30000  # 30s
    reasoning_ratio_threshold: 0.8  # 80% reasoning

# ============================================
# MODELO AUXILIAR
# ============================================
auxiliary:
  # Estrategia 3: Tarefas auxiliares usam Flash para economia
  default:
    model: "deepseek-v4-flash"
    provider: "deepseek"
    reasoning: "none"
  
  vision:
    provider: "openrouter"
    model: "google/gemini-2.5-flash"
    # NUNCA usar "auto" - risco de selecionar modelo com <64K context
  
  compression:
    model: "deepseek-v4-flash"
    provider: "deepseek"
    reasoning: "none"
  
  title_generation:
    model: "deepseek-v4-flash"
    provider: "deepseek"
    reasoning: "none"

# ============================================
# TOOLS
# ============================================
tools:
  max_concurrent: 32
  interactive:
    - clarify
    - ask_user
  
  # Estrategia 2: Parser V4
  parser:
    primary: "openai_structured"
    fallback:
      - "deepseek_v4_dsml"
      - "deepseek_v4_text"

# ============================================
# GATEWAY
# ============================================
gateway:
  # Estrategia 4: Circuit breaker no gateway
  circuit_breaker:
    enabled: true
    per_provider: true
  
  # Session hygiene
  session_hygiene:
    enabled: true
    compress_at: 0.85
  
  # Retry config
  retries:
    max: 3
    backoff: exponential
    base_delay: 1.0
    max_delay: 60.0
  
  # Non-retryable errors (fallback imediato)
  non_retryable:
    - 400
    - 401
    - 403
    - 422
```

---

## Variaveis de Ambiente

```bash
# Chaves de API
export DEEPSEEK_API_KEY="sk-..."
export OPENROUTER_API_KEY="sk-or-..."
export ANTHROPIC_API_KEY="sk-ant-..."

# Configuracoes do Hermes
export HERMES_HOME="$HOME/.hermes"
export HERMES_LOG_LEVEL="INFO"
export HERMES_V4_OPTIMIZATIONS="enabled"  # Feature flag

# Opcional: Habilitar compressao hierarquica
export HERMES_V4_HYBRID_COMPRESSION="enabled"

# Opcional: Habilitar router adaptativo
export HERMES_V4_ADAPTIVE_ROUTING="enabled"
```

---

## Instalacao dos Modulos

```bash
# 1. Clonar ou atualizar hermes-agent
cd ~/hermes-agent

# 2. Criar diretorio para modulos V4
mkdir -p agent/

# 3. Copiar os 9 novos arquivos
# (Os arquivos estao documentados em 04-Codigo-Implementacao.md)

# 4. Aplicar patches nos 8 arquivos existentes
# (Os diffs estao em 04-Codigo-Implementacao.md)

# 5. Verificar instalacao
python -c "
from agent.deepseek_v4_reasoning_pipeline import DeepSeekV4ReasoningPipeline
from agent.deepseek_v4_tool_parser import DeepSeekV4ToolParser
from agent.deepseek_v4_router import DeepSeekV4AdaptiveRouter
from agent.circuit_breaker import ProviderCircuitBreaker
from agent.hybrid_context_compressor import HybridContextCompressor
print('All V4 modules imported successfully')
"

# 6. Testar
pytest tests/test_v4_reasoning_pipeline.py -v
pytest tests/test_v4_tool_parser.py -v
pytest tests/test_v4_e2e.py -v
```

---

## Monitoramento Pos-Deploy

### Metricas a acompanhar nas primeiras 48h

```bash
# 1. Taxa de erro 400
grep -c "reasoning_content.*must be passed back" ~/.hermes/logs/errors.log
# Esperado: 0

# 2. Taxa de parsing de tool calls
python -c "
import json
from collections import Counter
counts = Counter()
with open('$HOME/.hermes/logs/v4_metrics.jsonl') as f:
    for line in f:
        data = json.loads(line)
        counts['total'] += data.get('tool_calls_total', 0)
        counts['text'] += data.get('tool_calls_as_text', 0)
rate = 1 - counts['text'] / max(counts['total'], 1)
print(f'Parse rate: {rate:.1%}')
"
# Esperado: >98%

# 3. Uptime do gateway
systemctl status hermes-gateway --no-pager
# Esperado: active (running)

# 4. Latencia media
python -c "
import json
latencies = []
with open('$HOME/.hermes/logs/v4_metrics.jsonl') as f:
    for line in f:
        data = json.loads(line)
        latencies.append(data.get('latency_ms', 0))
if latencies:
    print(f'Avg latency: {sum(latencies)/len(latencies):.0f}ms')
    print(f'P95 latency: {sorted(latencies)[int(len(latencies)*0.95)]:.0f}ms')
"
# Esperado: P95 < 30s para 1M context

# 5. Custo medio por sessao
python -c "
import json
costs = []
with open('$HOME/.hermes/logs/v4_metrics.jsonl') as f:
    for line in f:
        data = json.loads(line)
        costs.append(data.get('cost_usd', 0))
if costs:
    print(f'Avg cost/session: ${sum(costs)/len(costs):.4f}')
    print(f'Total cost: ${sum(costs):.4f}')
"
```

---

## Rollback Procedure

Se algo der errado, o rollback e simples:

```bash
# 1. Restaurar config backup
cp ~/.hermes/config.yaml.bak ~/.hermes/config.yaml

# 2. Desabilitar modulos V4
export HERMES_V4_OPTIMIZATIONS="disabled"

# 3. Reverter gateway/run.py
git checkout gateway/run.py

# 4. Reverter run_agent.py (faz backup primeiro!)
git checkout run_agent.py

# 5. Remover modulos V4 (opcional - se HERMES_V4_OPTIMIZATIONS=disabled, nao sao carregados)
# rm agent/deepseek_v4_*.py agent/circuit_breaker.py agent/hybrid_*.py ...

# 6. Restart
git checkout -- .
```

---

## Checklist Pre-Deploy

- [ ] Variaveis de ambiente configuradas (DEEPSEEK_API_KEY)
- [ ] Backup de config.yaml criado
- [ ] Todos os 8 patches aplicados
- [ ] Todos os 9 novos modulos copiados
- [ ] `pytest tests/test_v4_reasoning_pipeline.py` passa
- [ ] `pytest tests/test_v4_tool_parser.py` passa
- [ ] `pytest tests/test_v4_e2e.py` passa
- [ ] `pytest tests/test_v4_circuit_breaker.py` passa
- [ ] Import test passa (todos os modulos carregam)
- [ ] Config.yaml validado (sem erros de sintaxe)
- [ ] Gateway reiniciado e online
- [ ] Metricas de baseline coletadas

---

## Checklist Pos-Deploy (48h)

- [ ] 0 erros 400 de reasoning_content
- [ ] Tool call parse rate >98%
- [ ] Gateway uptime >99%
- [ ] Latencia P95 < 30s
- [ ] Custo medio por sessao aceitavel
- [ ] Nenhum crash de circuit breaker
- [ ] Usuarios reportam estabilidade
