# 01 - Analise de Arquitetura DeepSeek V4-Pro
## Fundamentos para Otimizacao do Hermes-Agent

---

## 1. Visao Geral da Arquitetura DeepSeek V4-Pro

O DeepSeek V4-Pro representa uma evolucao arquitetonica significativa em relacao ao V3/V3.2, com mudancas profundas que impactam diretamente como um agente AI deve interagir com o modelo. Compreender essas mudancas e prerequisite para qualquer otimizacao de harness.

### 1.1 Especificacoes Fundamentais

| Parametro | DeepSeek V4-Pro | DeepSeek V4-Flash |
|-----------|----------------|-------------------|
| Parametros Totais | 1.6T | 284B |
| Parametros Ativados | 49B | 13B |
| Contexto Maximo | 1M tokens | 1M tokens |
| Arquitetura MoE | DeepSeekMoE (384 experts, top-6) | DeepSeekMoE (256 experts, top-6) |
| Camadas Transformer | 61 | 43 |
| Hidden Dimension | 7168 | 4096 |
| Precision (Expert Weights) | FP4 | FP4 |
| Precision (QK Path) | FP4 | FP4 |

### 1.2 Inovacoes Arquiteturais Criticas

#### 1.2.1 Atencao Hibrida CSA + HCA

O mecanismo de atencao hibrida e a inovacao mais impactante para o harness:

**Compressed Sparse Attention (CSA):**
- Comprime KV cache de cada `m=4` tokens em 1 entrada
- Aplica DeepSeek Sparse Attention (DSA) com top-k=1024 entradas selecionadas
- Usa Lightning Indexer para selecao esparsa eficiente
- Mantem dependencias locais via Sliding Window Attention (n_win=128)

**Heavily Compressed Attention (HCA):**
- Comprime KV cache de cada `m'=128` tokens em 1 entrada
- Nao usa sparse attention - atencao densa sobre KV comprimido
- Usado em camadas iniciais (primeiras 2) e intercalado com CSA

**Eficiencia em 1M tokens:**
- FLOPs de inferencia: apenas 27% do V3.2
- KV cache: apenas 10% do V3.2
- Isso viabiliza contexto de 1M tokens na pratica

**Implicacao para o harness:** O modelo gerencia internamente a janela de 1M tokens atraves de compressao hierarquica. O harness deve espelhar essa logica de compressao no nivel de aplicacao para maximizar o proveito.

#### 1.2.2 Manifold-Constrained Hyper-Connections (mHC)

- Substitui conexoes residuais tradicionais
- Mapeamento residual restrito a matrizes duplamente estocasticas
- Fator de expansao n_hc=4 (4 ramos paralelos)
- Melhora estabilidade de treinamento e propagacao de sinal
- Iteracoes Sinkhorn-Knopp: t_max=20

**Implicacao para o harness:** A arquitetura multi-ramo significa que o modelo processa informacao em paralelo. O harness deve fornecer contexto estruturado que possa ser processado eficientemente pelos multiplos ramos.

#### 1.2.3 Muon Optimizer

- Usado para maioria dos parametros (exceto embedding, prediction head, RMSNorm)
- Iteracoes Newton-Schulz hibridas: 8 passos rapidos + 2 passos de estabilizacao
- Convergencia mais rapida e maior estabilidade
- Nao requer QK-Clip devido a RMSNorm nas queries/KV

### 1.3 Sistema de Raciocinio (Thinking Modes)

O V4-Pro possui **tres modos de raciocinio** distintos, controlados por parametros diferentes:

| Modo | Parametro API | Tokens Medios de Thinking | Caso de Uso |
|------|--------------|--------------------------|-------------|
| Non-think | `thinking: {type: "disabled"}` | 0 | Tarefas simples, respostas rapidas |
| Think High | `thinking: {type: "enabled"}` (padrao) | ~2,500 | Analise logica, problem-solving |
| Think Max | System prompt especial | ~12,000 | Exploracao de capacidade maxima |

**System prompt injetado para Think Max:**
```
Reasoning Effort: Absolute maximum with no shortcuts permitted.
You MUST be very thorough in your thinking and comprehensively decompose 
the problem to resolve the root cause, rigorously stress-testing your logic 
against all potential paths, edge cases, and adversarial scenarios.
Explicitly write out your entire deliberation process, documenting every 
intermediate step, considered alternative, and rejected hypothesis to ensure 
absolutely no assumption is left unchecked.
```

**Formato de resposta do thinking:**
```json
{
  "choices": [{
    "message": {
      "content": [
        {"type": "thinking", "thinking": "<raciocinio interno>"},
        {"type": "output", "output": "<resposta final>"}
      ]
    }
  }]
}
```

**IMPORTANTE:** A API DeepSeek V4 **exige** que o `reasoning_content` (ou o campo thinking) seja devolvido integralmente em todas as requisicoes subsequentes quando o thinking mode esta ativo. A omissao causa erro HTTP 400.

### 1.4 Schema de Tool Calls (DSML)

O V4-Pro introduz um novo formato de tool call baseado em XML com tokens especiais:

```xml
<|DSML|tool_calls>
<|DSML|invoke name="$TOOL_NAME">
<|DSML|parameter name="$PARAMETER_NAME" string="true|false">
$PARAMETER_VALUE
</|DSML|parameter>
...
</|DSML|invoke>
<|DSML|invoke name="$TOOL_NAME2">
...
</|DSML|invoke>
</|DSML|tool_calls>
```

**Regras:**
- Parametros string: `string="true"`, valor passado como esta
- Outros tipos (numeros, booleanos, arrays, objetos): `string="false"`, valor em JSON
- Se thinking_mode habilitado, raciocinio COMPLETO deve vir dentro de `<think>...</think>` ANTES de tool calls ou resposta final

**Tokens especiais auxiliares (Quick Instructions):**

| Token | Funcao |
|-------|--------|
| `<|action|>` | Determina se necessita web search |
| `<|title|>` | Gera titulo de conversao |
| `<|query|>` | Gera queries de busca |
| `<|authority|>` | Classifica demanda por autoridade |
| `<|domain|>` | Identifica dominio do prompt |
| `<|extracted_url|>` | Determina se URL deve ser lido |
| `<|read_url|>` | Leitura de URL |

### 1.5 Interleaved Thinking para Agentes

O V4-Pro melhora significativamente o gerenciamento de thinking em workflows agenticos:

**Cenario com Tools (tool-calling):**
- TODO o conteudo de raciocinio e preservado ao longo de TODA a conversa
- Diferente do V3.2 que descartava thinking a cada nova mensagem do usuario
- O V4-Pro mantem historia completa de raciocinio entre rounds, incluindo entre mensagens de usuario
- Permite manter uma cadeia de pensamento coerente em tarefas agenticas de horizonte longo

**Cenario sem Tools (conversacional):**
- Estrategia original preservada: raciocinio de turnos anteriores e descartado quando nova mensagem do usuario chega

**Aviso da documentacao oficial:** Frameworks que simulam interacoes de tool via mensagens de usuario (ex: Terminus) podem nao ativar o path de contexto tool-calling e, portanto, nao beneficiar do enhanced reasoning persistence.

### 1.6 Generative Reward Model (GRM)

O V4-Pro usa um sistema de recompensa generativo em vez de modelos de recompensa escalares tradicionais:

- O proprio modelo atua como GRM (Generative Reward Model)
- Avaliacao de trajectorias e geracao sao otimizadas conjuntamente
- O modelo usa seu proprio raciocinio interno para avaliar respostas
- Resulta em scoring altamente robusto
- Minimo de anotacoes humanas necessarias

**Implicacao para o harness:** O modelo tem capacidade intrinseca de auto-avaliacao. O harness pode explorar isso para self-correction loops.

---

## 2. Arquitetura do Hermes-Agent: Pontos de Intervencao

### 2.1 Visao Geral do Sistema

```
Entry Points
  |-- CLI (cli.py) - Terminal interativo
  |-- Gateway (gateway/run.py) - 20+ plataformas de mensagem
  |-- ACP (acp_adapter/) - IDE integration
  |-- API Server - OpenAI-compatible HTTP
  |
  v
AIAgent (run_agent.py) - Core orchestration
  |-- Prompt Builder (prompt_builder.py)
  |-- Provider Resolution (runtime_provider.py)
  |-- Tool Dispatch (model_tools.py)
  |-- Context Compression (context_compressor.py)
  |-- Session Storage (hermes_state.py)
  |
  v
Providers (plugins/model-providers/)
  |-- OpenRouter, Nous Portal, OpenAI, Anthropic, etc.
```

### 2.2 Componentes Criticos para Otimizacao

#### 2.2.1 AIAgent / run_agent.py (4439 linhas)

Responsabilidades:
- Loop principal de conversacao sincrono
- Construcao de system prompt (via prompt_builder.py)
- Selecao de provider/API mode
- Chamadas API interrompiveis
- Execucao de tool calls (sequencial/concorrente)
- Historico de conversacao em formato OpenAI
- Compressao, retries, fallback
- Budget de iteracoes

**Tres modos de API:**
1. `chat_completions` - OpenAI-compatible (OpenRouter, DeepSeek API)
2. `codex_responses` - OpenAI Codex / Responses API
3. `anthropic_messages` - Native Anthropic Messages API

**Funcoes criticas para DeepSeek V4:**
- `_copy_reasoning_content_for_api()` - Copia reasoning_content para mensagens API
- `_build_assistant_message()` - Constroi mensagem assistant a partir de resposta
- `_handle_max_iterations()` - Flush no maximo de iteracoes
- `_compress_context()` - Compressao de contexto

#### 2.2.2 Prompt Builder (agent/prompt_builder.py)

O system prompt e montado em camadas, nesta ordem:
1. Agent Identity (SOUL.md ou DEFAULT_AGENT_IDENTITY)
2. Tool-aware behavior guidance
3. Honcho static block
4. Optional system message
5. Frozen MEMORY snapshot
6. Frozen USER profile snapshot
7. Skills index
8. Context files (AGENTS.md, .cursorrules, etc.)
9. Timestamp / optional session ID
10. Platform hint

**Separacao critica:**
- Cached system prompt (estado persistente)
- API-call-time additions (adicionais efemeros)

#### 2.2.3 Provider Runtime (runtime_provider.py + auth.py)

Precedencia de resolucao:
1. Request explicito CLI/runtime
2. config.yaml model/provider config
3. Environment variables
4. Provider-specific defaults

**Provider families atuais:**
- OpenRouter (mais usado para DeepSeek)
- Nous Portal
- OpenAI Codex
- Anthropic (nativo)
- Copilot

#### 2.2.4 Context Compression (agent/context_compressor.py)

Sistema dual de compressao:

**Gateway Session Hygiene (85% threshold):**
- Pre-agent, estimativa aproximada
- Safety net para sessoes grandes

**Agent ContextCompressor (50% threshold, configuravel):**
- In-loop, contagem real de tokens
- Gerenciamento normal de contexto

**Algoritmo de compressao (4 fases):**
1. Prune old tool results (barato, sem LLM call)
2. Determine boundaries
3. Generate structured summary (via LLM auxiliar)
4. Assemble compressed messages

#### 2.2.5 Session Storage (hermes_state.py)

SQLite database (~/.hermes/state.db):
- Tabela `sessions` - metadata, token counts, billing
- Tabela `messages` - historico completo
- Tabela `messages_fts` - FTS5 para busca texto
- Tabela `messages_fts_trigram` - tokenizer trigram para CJK

**Coluna `reasoning_content`:** Existe no schema desde a adicao do suporte a Kimi/Moonshot, mas o gateway/run.py **nao preserva** esse campo durante o rebuild do agent_history (bug critico).

#### 2.2.6 Tool System (model_tools.py + tools/)

- 70+ ferramentas, 28 toolsets
- Registry em tools/registry.py
- Execucao sequencial ou concorrente (ThreadPoolExecutor)
- Tools marcados como "interactive" forcam execucao sequencial

---

## 3. Mapeamento: Arquitetura V4-Pro vs Hermes-Agent

### 3.1 Areas de Alineacao Natural

| Capacidade V4-Pro | Suporte Hermes | Nivel |
|-------------------|---------------|-------|
| 1M context window | Configuravel via model_metadata.py | Basico |
| Tool calls (DSML) | Parser existe (v3/v3.1), v4 pendente | Parcial |
| Thinking modes | Nao diferenciado por modelo | Inexistente |
| Interleaved thinking | Nao implementado | Inexistente |
| CSA/HCA compression | Compressao generica | Diferente |
| Quick Instructions | Nao utilizado | Inexistente |

### 3.2 Gaps Criticos Identificados

1. **reasoning_content nao persistido** - Gateway dropa campo durante DB reload
2. **Parser v4 inexistente** - So existe parser v3/v3.1, v4 usa DSML
3. **Tool calls como texto** - ~11% das chamadas vem como texto plano
4. **Modos de thinking nao diferenciados** - Hermes trata todos os modelos igual
5. **Interleaved thinking nao implementado** - Raciocinio descartado entre turns
6. **Circuit breaker inexistente** - Gateway crasha em vez de fazer fallback
7. **Compressao nao aware de CSA/HCA** - Nao espelha a hierarquia do modelo

---

## 4. Benchmarks de Referencia

### 4.1 Performance V4-Pro vs Concorrentes

| Benchmark | DeepSeek V4-Pro-Max | Claude-Opus-4.6-Max | GPT-5.4-xHigh | Gemini-3.1-Pro-High |
|-----------|--------------------|--------------------|---------------|---------------------|
| SimpleQA Verified | 57.9 | 46.2 | 45.3 | 75.6 |
| HLE Pass@1 | 37.7 | 40.0 | 39.8 | 44.4 |
| TerminalBench 2.0 | 67.9 | 65.4 | 75.1 | 68.5 |
| Codeforces Rating | 3052 | 2806 | 1683 | 3052 |
| SWE Verified | 80.8 | 80.8 | 80.6 | 67.9 |

### 4.2 Custo-Efetividade

| Modelo | Input/1M | Output/1M | TB2 Score | Custo/Tarefa TB2 |
|--------|---------|----------|-----------|-----------------|
| V4-Flash | $0.14 | $0.28 | ~60% | $0.003 |
| V4-Pro (high) | $1.74 | $3.48 | 67.9% | $0.025 |
| V4-Pro-Max | $1.74 | $3.48 | 70%+ | $0.108 |
| GPT-5.5 | $5.00 | $30.00 | 82.7% | $0.215 |

---

## 5. Implicacoes Estrategicas

### 5.1 Por Que o V4-Pro Subutiliza Ferramentas no Hermes

O DeepSeek V4-Pro tem capacidade de usar ferramentas sofisticadamente (evidenciado pelo schema DSML e pelo GRM), mas no Hermes enfrenta:

1. **Parser incompativel** - O parser v3/v3.1 nao entende DSML, tool calls vazam como texto
2. **Raciocinio interrompido** - Sem interleaved thinking, o modelo perde contexto entre turns
3. **Contexto desperdicado** - Sem compressao hierarquica CSA/HCA, o modelo nao aproveita 1M tokens
4. **Sem Quick Instructions** - Tokens especiais que poderiam melhorar TTFF e precisao de routing

### 5.2 Oportunidade: 98% Harness, 2% LLM

Como o Claude Code demonstra, o sucesso de um agente e 98% harness e 2% LLM. O V4-Pro tem arquitetura superior (CSA/HCA, GRM, 1M context), mas precisa de um harness que:

- Entenda sua arquitetura de atencao hibrida
- Gerencie thinking modes corretamente
- Persista reasoning_content fielmente
- Parseie DSML corretamente
- Use Quick Instructions para tarefas auxiliares
- Implemente compressao hierarquica alinhada com CSA/HCA
