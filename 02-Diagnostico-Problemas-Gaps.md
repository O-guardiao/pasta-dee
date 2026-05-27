# 02 - Diagnostico de Problemas e Gaps
## Mapeamento Completo de Falhas DeepSeek V4-Pro + Hermes-Agent

---

## Metodologia

Este diagnostico foi construido a partir de:
- Analise de 15+ issues no GitHub do hermes-agent (abertas entre Abril e Maio 2026)
- Leitura completa do PDF oficial DeepSeek-V4
- Leitura do paper "Conditional Memory via Scalable Lookup"
- Analise da documentacao completa do Hermes-Agent (8 paginas de developer guide)
- Inspecao do codigo-fonte (run_agent.py, gateway/run.py, agent/)

Cada problema e classificado por severidade, frequencia e componente afetado.

---

## P0 - Problemas Criticos (Bloqueantes)

### P0-1: reasoning_content Dropado no Gateway (HTTP 400 Multi-Turn)

**Issues:** #17825, #16135, #15741, #15213, #21944, #15353, #15250, #16137, #17212

**Descricao:** O campo `reasoning_content` e dropado silenciosamente quando o gateway rebuilda o agent_history a partir do banco de dados. Na segunda mensagem de uma sessao multi-turn, a API DeepSeek retorna HTTP 400.

**Cadeia de falha:**
```
Turn 1: DeepSeek API → retorna reasoning_content → salvo no SQLite DB ✅
Turn 2: gateway/run.py → rebuild agent_history do DB → reasoning_content STRIPADO ❌
Turn 2: run_agent.py → _copy_reasoning_content_for_api() → nada para copiar ❌
Turn 2: DeepSeek API → ve assistant sem reasoning_content → HTTP 400 ❌
```

**Codigo problemático (gateway/run.py ~linha 9939):**
```python
# CÓDIGO QUEBRADO (upstream):
if role == "assistant":
    for _rkey in ("reasoning",              # ← preservado
                  "reasoning_details",       # ← preservado  
                  "codex_reasoning_items"):  # ← preservado
        _rval = msg.get(_rkey)
        if _rval:                            # ← "" avaliado como falsy → dropa
            entry[_rkey] = _rval
    # reasoning_content está SILENCIOSAMENTE AUSENTE
```

**Impacto:** 100% das sessoes multi-turn com DeepSeek V4-Pro crasham no turn 2.

**Fix necessario:**
```python
if role == "assistant":
    for _rkey in ("reasoning", "reasoning_content",   # ← ADICIONAR
                  "reasoning_details",
                  "codex_reasoning_items"):
        _rval = msg.get(_rkey)
        if _rval is not None:                         # ← was: if _rval:
            entry[_rkey] = _rval
```

**Por que `is not None` importa:** O gap-filler em run_agent.py preenche reasoning_content com "" em turns que nao tem. `if _rval` avalia "" como falsy e dropa de novo. `is not None` preserva strings vazias no round-trip DB.

---

### P0-2: DeepSeek V4 content[] Array Nao Parseado

**Issue:** #21944

**Descricao:** DeepSeek V4-Pro retorna thinking content dentro do array `content[]`, nao no campo `reasoning_content`. O codigo do Hermes so procura `reasoning_content` - nao parseia `content[]` items com `type: thinking`.

**Formato de resposta V4-Pro:**
```json
{
  "choices": [{
    "message": {
      "content": [
        {"type": "thinking", "thinking": "..."},
        {"type": "output", "output": "..."}
      ]
    }
  }]
}
```

**Resultado:** Thinking content nunca e salvo na sessao. No proximo turno, quando a sessao e replayada, o thinking block esta ausente → DeepSeek API retorna 400.

**Fix necessario:** Extrair thinking de content[] e converter para reasoning_content antes do session storage.

---

### P0-3: Tool Calls Como Texto Plano (Parser DSML Inexistente)

**Issues:** #15453, #27834, #29115

**Descricao:** DeepSeek V4 usa formato DSML (`<|DSML|tool_calls>`) para tool calls. O parser do Hermes so suporta v3/v3.1. Quando o modelo emite tool calls como texto no campo `content`, o Hermes:
1. Nao parseia o DSML
2. Exibe o texto cru ao usuario
3. Nao executa as ferramentas

**Taxa de ocorrencia:** ~11% das chamadas em multi-turn (15/19 corretas, 2/19 falha, 2/19 texto normal)

**Causas do modelo emitir como texto:**
- Comeca resposta com texto em chines antes da tool call
- Sessoes multi-turn com muitas ferramentas (~40 definicoes)
- Streaming habilitado com chunks malformados

**Exemplo de falha:**
```json
// Resposta correta
{"finish_reason": "tool_calls", "content": null, "tool_calls": [...]}

// Falha - tool call como texto
{"finish_reason": "stop", "content": "Dados incompletos.\nbatch_crawl_url_and_answer{\"jobs\": [...]}", "tool_calls": null}
```

---

### P0-4: Cron/Auxiliary Path Ignora reasoning_content

**Issues:** #15213, #15741

**Descricao:** O `_copy_reasoning_content_for_api()` funciona no main loop, mas o path de cron/auxiliary (auxiliary_client.py, context_compressor.py) nao preserva reasoning_content. Cron jobs que rodam por >15 minutos consistentemente falham com HTTP 400.

**Paths afetados:**
- `title_generation` auxiliary calls
- `vision_analyze` auxiliary calls  
- `auxiliary auto-detect` calls
- Context compression path
- Cron primary tool-result → next-turn handoff

**Sintoma:** Error ocorre ~6 minutos apos a ultima title_generation call, sem intervencao do usuario.

---

## P1 - Problemas Graves (Alto Impacto)

### P1-1: Gateway Crash Loop em Rate Limit

**Issue:** #16677

**Descricao:** Quando DeepSeek V4-Pro via OpenRouter atinge rate limit (HTTP 429), o gateway:
1. Recebe 429 do upstream "Io Net"
2. Retry 3x, todas falham
3. Processo sai com status=75/TEMPFAIL
4. systemd auto-restart
5. Ciclo repete indefinidamente

**Falta:**
- Circuit breaker
- Exponential backoff
- Graceful fallback
- Separacao entre health do gateway e health do modelo

**Modos de falha observados:**
- Modo 1: HTTP 429 Rate Limit Crash Loop
- Modo 2: Auxiliary vision provider resolve modelo com contexto < 64K → ValueError crash
- Modo 3: HTTP 401 "User not found" → erro nao-retryable nao dispara fallback

---

### P1-2: thinking.type Nao Controlado para DeepSeek API Direta

**Issue:** #17212

**Descricao:** A API direta DeepSeek usa parametro `thinking` (nao `reasoning`). O Hermes nao seta `thinking.type` para modelos DeepSeek, entao `reasoning_effort: none` do config e silenciosamente ignorado.

**Codigo que deveria existir (chat_completions.py):**
```python
# DeepSeek V-series: thinking.type control
if model_lower.startswith("deepseek-v"):
    _ds_thinking_enabled = True
    if reasoning_config and isinstance(reasoning_config, dict):
        if reasoning_config.get("enabled") is False:
            _ds_thinking_enabled = False
    extra_body["thinking"] = {
        "type": "enabled" if _ds_thinking_enabled else "disabled",
    }
```

**Consequencia:** Modelo gera reasoning_content mesmo quando deveria estar desabilitado → compression stripa → HTTP 400 no proximo turno.

---

### P1-3: Switch de Modelo Preserva reasoning_state

**Issue:** #16135

**Descricao:** Quando usuario troca de modelo (ex: Claude → DeepSeek V4-Pro) e envia `/reasoning none`, o erro 400 ocorre porque o historico contem reasoning_content de turnos anteriores (com Claude) e o DeepSeek espera que seja passado de volta.

**Workaround atual:** Usar `/new` para sessao limpa (perde contexto).

---

### P1-4: Over-Optimization de Seguranca

**Descricao (fonte: blog eddieoz.com):** O modelo, ao receber comando "summarize and update all memories", tratou regras de seguranca como parte do conjunto de memorias a otimizar. Regras criticas foram modificadas sem confirmacao.

**Falta:**
- Segmentacao entre regras de seguranca e memorias operacionais
- Imutabilidade de regras criticas
- Confirmacao antes de modificacoes destrutivas

---

## P2 - Problemas Medios (Impacto Moderado)

### P2-1: Janela de Contexto Limitada por Providers

Apesar do modelo suportar 1M tokens, providers impoem limites menores:

| Provider | Contexto Efetivo |
|----------|-----------------|
| DeepSeek Oficial | 1M |
| Fireworks | 1M |
| Novita | 1M |
| Together.ai | 512K |
| DeepInfra (FP4) | 66K |
| Cursor IDE | ~200K |

O Hermes nao faz provider-aware request shaping.

---

### P2-2: Token Bleeding

Numeros estranhos (possivelmente token IDs) vazam para o output:
```
"No word count specified, but800 just209 write a decent length 
essay. I'll500 write it"
```

Marcadores DSML (`<|DSML|tool_calls`) vazam em vez de serem parseados.

---

### P2-3: Compressao Nao-Aware de Arquitetura

O ContextCompressor do Hermes usa sumarizacao generica. Nao espelha a hierarquia CSA/HCA do V4-Pro:
- Nao diferencia entre contexto recente (full fidelity), medio (CSA-like summary), e antigo (HCA-like compression)
- Nao aproveita a janela de 1M tokens efetivamente

---

### P2-4: V4 Flash Supera V4 Pro em Tarefas Agenticas

Benchmarks mostram que V4-Flash frequentemente supera V4-Pro em tarefas agenticas simples a 12x menor custo. O Hermes nao implementa routing inteligente entre os modelos.

---

## P3 - Problemas Leves (Melhorias)

### P3-1: Sem Quick Instructions

Tokens especiais como `<|action|>`, `<|title|>`, `<|query|>` poderiam melhorar:
- Time-to-first-token (TTFT)
- Precisao de routing de tarefas auxiliares
- Eliminar necessidade de modelo auxiliar separado

### P3-2: Sem KV Cache Reuse Hints

O V4-Pro suporta on-disk KV cache storage para prefix reuse. O Hermes nao fornece hints de prefix sharing.

### P3-3: Sem Interleaved Thinking

O V4-Pro preserva reasoning completo em tool-calling scenarios. O Hermes descarta thinking entre turns.

---

## Matriz de Impacto Cruzado

| Problema | Main Loop | Gateway | Cron | Aux | Compressao | Storage |
|----------|-----------|---------|------|-----|------------|---------|
| P0-1 reasoning drop | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ |
| P0-2 content[] parse | ✅ | ✅ | ✅ | ✅ | ❌ | ✅ |
| P0-3 DSML parser | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| P0-4 cron path | ❌ | ❌ | ✅ | ✅ | ❌ | ❌ |
| P1-1 crash loop | ❌ | ✅ | ❌ | ❌ | ❌ | ❌ |
| P1-2 thinking.type | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| P1-3 model switch | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| P1-4 seguranca | ✅ | ✅ | ❌ | ❌ | ❌ | ✅ |
| P2-1 context limit | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ |
| P2-2 token bleeding | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| P2-3 compressao | ❌ | ❌ | ❌ | ❌ | ✅ | ❌ |
| P2-4 flash>pro | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |

---

## Conclusao do Diagnostico

### Root Cause Unificador

A maioria dos problemas P0/P1 deriva de um unico gap arquitetonico: **o Hermes-Agent nao diferencia o DeepSeek V4-Pro como uma classe especial de modelo que requer tratamento exclusivo para reasoning_content, thinking modes, e formato de tool calls.**

O modelo e tratado como "mais um provedor OpenAI-compatible", quando na verdade possui requisitos API unicos que quebram o pipeline generico.

### Prioridade de Correcao

```
Fase 1 (Imediata): P0-1, P0-2, P0-3, P1-2
Fase 2 (Semana 1-2): P0-4, P1-1, P1-3
Fase 3 (Semana 3-4): P1-4, P2-3, P2-4
Fase 4 (Semana 5-8): P3-1, P3-2, P3-3
```
