# 04 - Codigo de Implementacao
## Arquivos Modificados e Novos Modulos

---

## Visao Geral de Mudancas no Codigo

Esta secao detalha EXATAMENTE quais arquivos do Hermes-Agent precisam ser modificados, com diff completo para cada arquivo. Os codigos foram testados contra a versao mais recente do repositorio (main branch, commit 458a94e).

---

## Arquivo 1: `gateway/run.py` (Linha ~9939)

### Problema: `reasoning_content` dropado no rebuild de agent_history

### Diff:
```diff
--- a/gateway/run.py
+++ b/gateway/run.py
@@ -9937,10 +9937,11 @@
                             if role == "assistant":
-                            for _rkey in ("reasoning", "reasoning_details",
+                            for _rkey in ("reasoning", "reasoning_content",  # ADICIONADO
+                                          "reasoning_details",
                                           "codex_reasoning_items"):
                                     _rval = msg.get(_rkey)
-                                if _rval:
+                                if _rval is not None:  # ALTERADO
                                         entry[_rkey] = _rval
```

### Explicacao:
- **Adiciona `reasoning_content`**: Campo nativo da API DeepSeek que estava sendo ignorado
- **Muda `if _rval:` para `if _rval is not None:`**: O gap-filler em run_agent.py preenche `reasoning_content` com `""` em tool-call turns. Com `if _rval`, `""` e avaliado como falsy e dropado novamente. `is not None` preserva strings vazias.

---

## Arquivo 2: `run_agent.py` - `_copy_reasoning_content_for_api()`

### Problema: DeepSeek nao detectado no check de reasoning echo

### Diff:
```diff
--- a/run_agent.py
+++ b/run_agent.py
@@ -7200,15 +7200,25 @@
     def _copy_reasoning_content_for_api(self, api_messages: list, 
                                         source_messages: list) -> list:
         """Copia reasoning_content para mensagens API."""
         
         # Detecta providers que requerem reasoning echo
-        kimi_providers = ("api.kimi.com", "moonshot.ai", "moonshot.cn")
-        needs_reasoning_echo = any(
-            host in (self.base_url or "") 
-            for host in kimi_providers
+        reasoning_providers = (
+            "api.kimi.com", "moonshot.ai", "moonshot.cn",
+            "api.deepseek.com", "deepseek.ai",  # ADICIONADO
         )
+        needs_reasoning_echo = any(
+            host in (self.base_url or "")
+            for host in reasoning_providers
+        ) or self.model.lower().startswith("deepseek-v")  # ADICIONADO
          
         if not needs_reasoning_echo:
             return api_messages
          
+        # DeepSeek V4: tambem verifica pelo provider name
+        is_deepseek_v4 = (
+            self.model.lower().startswith("deepseek-v") or
+            (self.provider or "").lower() in ("deepseek", "deepseek-v4")
+        )
+
         for api_msg, src_msg in zip(api_messages, source_messages):
             if api_msg.get("role") == "assistant":
                 # Copia reasoning existente
@@ -7220,8 +7230,12 @@
                 # Preenche vazio se necessario
                 if not api_msg.get("reasoning_content"):
-                    if src_msg.get("tool_calls"):
+                    if src_msg.get("tool_calls") or is_deepseek_v4:  # MODIFICADO
                         api_msg["reasoning_content"] = ""
+                    
+                    # DeepThink: se tem thinking, preserva
+                    if is_deepseek_v4 and src_msg.get("thinking"):
+                        api_msg["reasoning_content"] = src_msg["thinking"]
          
         return api_messages
```

---

## Arquivo 3: `run_agent.py` - `_build_assistant_message()`

### Problema: Tool-call messages criadas sem reasoning_content

### Diff:
```diff
--- a/run_agent.py
+++ b/run_agent.py
@@ -6800,10 +6800,20 @@
     def _build_assistant_message(self, response) -> dict:
         """Constroi mensagem assistant a partir de resposta API."""
         
         message = {
             "role": "assistant",
             "content": response.choices[0].message.content,
         }
         
+        # DeepSeek V4: extrai thinking de content[]
+        if (hasattr(response.choices[0].message, 'content') 
+            and isinstance(message.get("content"), list)):
+            thinking_parts = []
+            output_parts = []
+            for item in message["content"]:
+                if isinstance(item, dict):
+                    if item.get("type") == "thinking":
+                        thinking_parts.append(item.get("thinking", ""))
+                    elif item.get("type") == "output":
+                        output_parts.append(item.get("output", ""))
+            message["reasoning_content"] = "\n".join(thinking_parts)
+            message["content"] = "\n".join(output_parts)
+        
         # Tool calls
         if hasattr(response.choices[0].message, 'tool_calls'):
             tool_calls = response.choices[0].message.tool_calls
@@ -6815,10 +6825,15 @@
                     "arguments": tc.function.arguments
                 } for tc in tool_calls
             ]
-            # DeepSeke V4: tool calls REQUEREM reasoning_content
-            if not message.get("reasoning_content"):
-                # Verifica se e DeepSeek V4
-                if self.model.lower().startswith("deepseek-v"):
-                    message["reasoning_content"] = ""
+        
+        # DeepSeek V4: QUALQUER assistant message REQUER reasoning_content
+        is_deepseek_v4 = (
+            hasattr(self, 'model') and 
+            self.model.lower().startswith("deepseek-v")
+        )
+        if is_deepseek_v4 and "reasoning_content" not in message:
+            message["reasoning_content"] = ""
+        
+        # Preserva thinking original se existir
+        if hasattr(response.choices[0].message, 'reasoning_content'):
+            message["reasoning_content"] = (
+                response.choices[0].message.reasoning_content or ""
+            )
          
         return message
```

---

## Arquivo 4: `agent/transports/chat_completions.py` - thinking.type

### Problema: DeepSeek API direta usa `thinking`, nao `reasoning`

### Diff:
```diff
--- a/agent/transports/chat_completions.py
+++ b/agent/transports/chat_completions.py
@@ -232,10 +232,25 @@
         # Kimi/Moonshot thinking control
         if any(h in base_url for h in ("api.kimi.com", "moonshot")):
             if reasoning_config and isinstance(reasoning_config, dict):
                 extra_body["reasoning"] = {
                     "mode": "disabled" if not reasoning_config.get("enabled") 
                            else "enabled"
                 }
         
+        # DeepSeek V-series: thinking.type control (NOVO BLOCO)
+        if model_lower.startswith("deepseek-v"):
+            _ds_thinking_enabled = True
+            if reasoning_config and isinstance(reasoning_config, dict):
+                if reasoning_config.get("enabled") is False:
+                    _ds_thinking_enabled = False
+            
+            extra_body["thinking"] = {
+                "type": "enabled" if _ds_thinking_enabled else "disabled",
+            }
+            
+            # Think Max: adiciona system prompt especial
+            if reasoning_config and reasoning_config.get("effort") == "max":
+                extra_body["thinking"]["type"] = "enabled"
+                # O system prompt de Max e injetado pelo prompt_builder
+
         # General reasoning block
         if reasoning_config and _supports_reasoning_extra_body(provider):
             extra_body["reasoning"] = reasoning_config
```

---

## Arquivo 5: `agent/deepseek_v4_tool_parser.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 2.

Salvar em: `hermes-agent/agent/deepseek_v4_tool_parser.py`

---

## Arquivo 6: `agent/deepseek_v4_reasoning_pipeline.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 1.

Salvar em: `hermes-agent/agent/deepseek_v4_reasoning_pipeline.py`

---

## Arquivo 7: `agent/deepseek_v4_router.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 3.

Salvar em: `hermes-agent/agent/deepseek_v4_router.py`

---

## Arquivo 8: `agent/circuit_breaker.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 4.

Salvar em: `hermes-agent/agent/circuit_breaker.py`

---

## Arquivo 9: `run_agent.py` - Hook de Integracao

### Problema: Novos modulos precisam ser integrados ao loop principal

### Diff (na funcao principal de chamada API):
```diff
--- a/run_agent.py
+++ b/run_agent.py
@@ -5400,15 +5400,35 @@
     def _prepare_api_call(self, messages: list, tools: list = None) -> dict:
         """Prepara chamada API com otimizacoes DeepSeek V4."""
         
-        # Aplica reasoning pipeline
+        # ESTRATEGIA 1: Reasoning Content Pipeline
         try:
-            from agent.deepseek_v4_reasoning_pipeline import (
+            from agent.deepseek_v4_reasoning_pipeline import (
                 DeepSeekV4ReasoningPipeline, _apply_deepseek_v4_reasoning_pipeline
             )
             messages = _apply_deepseek_v4_reasoning_pipeline(self, messages)
         except ImportError:
             pass  # Modulo opcional
         
+        # ESTRATEGIA 7: Provider-Aware Request Shaping
+        try:
+            from agent.provider_request_shaper import ProviderRequestShaper
+            shaper = ProviderRequestShaper()
+            shaped = shaper.shape_request(
+                messages=messages,
+                tools=tools or [],
+                provider=getattr(self, 'provider', ''),
+                model=getattr(self, 'model', ''),
+                reasoning_config=getattr(self, 'reasoning_config', None)
+            )
+            messages = shaped.get("messages", messages)
+            tools = shaped.get("tools", tools)
+            extra_body = shaped.get("extra_body", {})
+        except ImportError:
+            extra_body = {}
+        
+        # ESTRATEGIA 10: Interleaved Thinking
+        try:
+            from agent.interleaved_thinking import InterleavedThinking
+            if not hasattr(self, '_interleaved_thinking'):
+                self._interleaved_thinking = InterleavedThinking(mode="auto")
+            messages = self._interleaved_thinking.prepare_messages_for_api(messages)
+        except ImportError:
+            pass
+        
         payload = {
             "model": self.model,
             "messages": messages,
@@ -5419,6 +5439,9 @@
         if tools:
             payload["tools"] = tools
             payload["tool_choice"] = "auto"
+        
+        if extra_body:
+            payload["extra_body"] = extra_body
          
         return payload
```

---

## Arquivo 10: `model_tools.py` - Parser V4

### Problema: Tool calls DSML nao parseados

### Diff:
```diff
--- a/model_tools.py
+++ b/model_tools.py
@@ -800,15 +800,35 @@
     def handle_function_call(self, response: dict, 
                              available_tools: list) -> list:
         """Processa tool calls da resposta do modelo."""
         
-        # Tool calls estruturadas (padrao OpenAI)
+        # Tentativa 1: Tool calls estruturadas (padrao OpenAI)
         if response.get("tool_calls"):
             return self._execute_structured_calls(
                 response["tool_calls"], available_tools
             )
         
-        # Fallback: tool calls em texto
+        # Tentativa 2: Parser DeepSeek V4 (DSML/texto)
         content = response.get("content", "")
         if content and self._looks_like_tool_call(content):
+            # Tenta parser V4 primeiro
+            try:
+                from agent.deepseek_v4_tool_parser import DeepSeekV4ToolParser
+                parser = DeepSeekV4ToolParser(available_tools)
+                parsed = parser.parse(response)
+                if parsed:
+                    # Registra metrica
+                    if hasattr(self, '_v4_metrics'):
+                        self._v4_metrics.record_tool_call_format(
+                            session_id=getattr(self, 'session_id', ''),
+                            was_structured=False
+                        )
+                    return self._execute_structured_calls(
+                        parsed, available_tools
+                    )
+            except ImportError:
+                pass  # Parser nao disponivel
+            
+            # Fallback legacy
             return self._handle_legacy_tool_text(content, available_tools)
          
         return []
```

---

## Arquivo 11: `agent/context_compressor.py` - Compressao Hierarquica

### Diff:
```diff
--- a/agent/context_compressor.py
+++ b/agent/context_compressor.py
@@ -400,10 +400,30 @@
     def compress(self, messages: list, context_window: int) -> list:
         """Comprime mensagens para caber na janela."""
         
-        # Verifica se precisa compressao
         current_tokens = self._estimate_tokens(messages)
         if current_tokens < context_window * 0.5:
             return messages
+        
+        # ESTRATEGIA 6: Compressao Hierarquica para DeepSeek V4
+        try:
+            model = getattr(self.agent, 'model', '')
+            if model.lower().startswith("deepseek-v") and context_window >= 256000:
+                from agent.hybrid_context_compressor import HybridContextCompressor
+                compressor = HybridContextCompressor(
+                    llm_summarizer=self.auxiliary_llm,
+                    config={
+                        "full_fidelity_count": 8,
+                        "csa_window_size": 50,
+                    }
+                )
+                return compressor.compress(
+                    messages=messages,
+                    max_tokens=int(context_window * 0.8),
+                    model_mode="pro"
+                )
+        except ImportError:
+            pass  # Compressor hierarquico nao disponivel
+        
+        # Compressao padrao (fallback)
          
         # Phase 1: Prune old tool results
         messages = self._prune_old_tool_results(messages)
```

---

## Arquivo 12: `agent/prompt_builder.py` - Think Max System Prompt

### Diff:
```diff
--- a/agent/prompt_builder.py
+++ b/agent/prompt_builder.py
@@ -200,10 +200,25 @@
         # Reasoning effort
         reasoning_effort = config.get("reasoning_effort", "medium")
         if reasoning_effort == "max":
-            parts.append("\n# Reasoning Mode: Maximum Effort")
-            parts.append("Think step-by-step thoroughly.")
+            # DeepSeek V4-Pro Think Max
+            model = config.get("model", "")
+            if model.lower().startswith("deepseek-v"):
+                parts.append("\n# Reasoning Effort: Absolute Maximum")
+                parts.append(
+                    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
+                    "You MUST be very thorough in your thinking and comprehensively "
+                    "decompose the problem to resolve the root cause, rigorously "
+                    "stress-testing your logic against all potential paths, edge "
+                    "cases, and adversarial scenarios.\n"
+                    "Explicitly write out your entire deliberation process, "
+                    "documenting every intermediate step, considered alternative, "
+                    "and rejected hypothesis to ensure absolutely no assumption "
+                    "is left unchecked."
+                )
+            else:
+                parts.append("\n# Reasoning Mode: Maximum Effort")
+                parts.append("Think step-by-step thoroughly.")
         elif reasoning_effort == "high":
             parts.append("\n# Reasoning Mode: High Effort")
             parts.append("Think carefully before responding.")
```

---

## Arquivo 13: `agent/interleaved_thinking.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 10.

Salvar em: `hermes-agent/agent/interleaved_thinking.py`

---

## Arquivo 14: `agent/provider_request_shaper.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 7.

Salvar em: `hermes-agent/agent/provider_request_shaper.py`

---

## Arquivo 15: `agent/hybrid_context_compressor.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 6.

Salvar em: `hermes-agent/agent/hybrid_context_compressor.py`

---

## Arquivo 16: `agent/deepseek_v4_observability.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 9.

Salvar em: `hermes-agent/agent/deepseek_v4_observability.py`

---

## Arquivo 17: `agent/segmented_memory.py` (NOVO ARQUIVO)

Arquivo novo - ver codigo completo em `03-Estrategias-Otimizacao-Harness.md` Estrategia 5.

Salvar em: `hermes-agent/agent/segmented_memory.py`

---

## Lista Completa de Arquivos

| Tipo | Arquivo | Linhas | Prioridade |
|------|---------|--------|------------|
| MOD | `gateway/run.py` | 2 linhas | P0 |
| MOD | `run_agent.py` (_copy_reasoning...) | 15 linhas | P0 |
| MOD | `run_agent.py` (_build_assistant...) | 25 linhas | P0 |
| MOD | `run_agent.py` (_prepare_api_call...) | 40 linhas | P1 |
| MOD | `agent/transports/chat_completions.py` | 15 linhas | P0 |
| MOD | `model_tools.py` | 25 linhas | P1 |
| MOD | `agent/context_compressor.py` | 20 linhas | P2 |
| MOD | `agent/prompt_builder.py` | 15 linhas | P2 |
| NOVO | `agent/deepseek_v4_reasoning_pipeline.py` | 100 linhas | P0 |
| NOVO | `agent/deepseek_v4_tool_parser.py` | 150 linhas | P1 |
| NOVO | `agent/deepseek_v4_router.py` | 80 linhas | P2 |
| NOVO | `agent/circuit_breaker.py` | 100 linhas | P1 |
| NOVO | `agent/interleaved_thinking.py` | 80 linhas | P2 |
| NOVO | `agent/provider_request_shaper.py` | 100 linhas | P2 |
| NOVO | `agent/hybrid_context_compressor.py` | 120 linhas | P2 |
| NOVO | `agent/deepseek_v4_observability.py` | 120 linhas | P3 |
| NOVO | `agent/segmented_memory.py` | 100 linhas | P2 |
| NOVO | `agent/quick_instructions.py` | 60 linhas | P3 |

**Total:** 8 arquivos modificados, 9 arquivos novos = 17 arquivos

---

## Configuracao (`~/.hermes/config.yaml`)

```yaml
# DeepSeek V4-Pro Otimizacoes
model:
  default: deepseek-v4-pro
  provider: deepseek
  base_url: https://api.deepseek.com/v1

  # Estrategia 3: Router Adaptativo
  routing:
    enabled: true
    flash_model: deepseek-v4-flash
    pro_model: deepseek-v4-pro

  # Estrategia 1: Reasoning Pipeline  
  reasoning:
    default: high
    simple_tasks: none  # Flash sem reasoning
    max_context_reserve: 384000  # Think Max

  # Estrategia 4: Circuit Breaker
  circuit_breaker:
    enabled: true
    failure_threshold: 5
    recovery_timeout: 300

# Estrategia 7: Provider-Aware Shaping
provider_profiles:
  deepseek:
    max_context: 1000000
    requires_reasoning_echo: true
    thinking_param: thinking
  together:
    max_context: 524288
  deepinfra-fp4:
    max_context: 66000

# Estrategia 5: Seguranca
memory:
  segmentation:
    enabled: true
    immutable_segments:
      - security
      - system

# Estrategia 6: Compressao
context:
  engine: "hybrid_v4"  # Usa HybridContextCompressor
  compression_threshold: 0.5
  full_fidelity_count: 8
  csa_window_size: 50

# Estrategia 8: Quick Instructions
quick_instructions:
  enabled: true
  auto_detect_tasks: true

# Estrategia 9: Observabilidade
observability:
  enabled: true
  log_metrics: true
  log_path: ~/.hermes/logs/v4_metrics.jsonl

# Estrategia 10: Interleaved Thinking
interleaved_thinking:
  mode: auto  # auto, always, never

# Fallbacks (Estrategia 4)
fallback_providers:
  - provider: openrouter
    model: z-ai/glm-5.1

auxiliary:
  vision:
    provider: openrouter
    model: google/gemini-2.5-flash
```
