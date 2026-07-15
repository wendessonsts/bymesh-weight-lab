# Estudo revalidado: Qwen3-30B-A3B Q6 bit-exato em 15 GB — resultado e limite para 40 tok/s

**Data do estudo:** julho/2026
**Modelo de referência:** `qwen3-30b-a3b-q6/weights.gguf` (25,09 GB, 30,53 bi parâmetros, Q6_K)
**Máquina de medição:** Apple M4 Pro, 24 GB RAM unificada, SSD NVMe interno
**Requisito inegociável de representação:** os bytes Q6_K servidos ao matmul
são bit a bit idênticos aos do arquivo original. Isso evita requantização ou
perda nos pesos; a paridade numérica ponta a ponta do decoder é um gate separado
e agora passa no fixture longo, com diferença de 0,320% de PPL.

O documento preserva as hipóteses do estudo original para auditoria, mas a
seção **9.1 — Revalidação** é a fonte de verdade. Números modelados são
identificados como projeção; `decode` com logits apenas no último token não é
aceite de geração. O gate usa `perplexity`/`generate`, que calculam logits em
todo token.

---

## 1. A pergunta original e a resposta em uma linha

> "Dá para representar um GGUF Q6 de 25 GB em 15 GB, exatamente, e rodar mais rápido?"

**Compressão exata: não** (teto medido de 3,2%). **Residência gerenciada: sim** —
o modelo roda em ≤15 GB de RSS com os mesmos bytes Q6_K. Após a fase 3+, o
melhor aceite limpo mediu **18,504 tok/s em 15 GB**, contra 16,869 tok/s do
baseline controlado (+9,7%). Os antigos 43 tok/s eram projeção de banda, não
medição; **40 tok/s single-stream permanece reprovado**.

---

## 2. Estágio 1 — Orçamento (`analyze.py budget`)

| Grandeza | Valor |
|---|---:|
| Storage Q6_K dos tensores | 25.086.562.304 bytes |
| Parâmetros | 30.532.122.624 |
| Q6_K real | 210 bytes / 256 valores = **6,5625 bits/peso** |
| Alvo 15 GB | **3,929 bits/peso** |
| Redução necessária | **40,2%** |

Estrutura do super-bloco Q6_K (validada contra `decode_q6_k` em
`crates/bymesh-worker/src/transformer/quant.rs`): 128 bytes de nibbles baixos +
64 bytes de pares altos (256 códigos de 6 bits em [0,63]) + 16 subescalas int8 +
1 escala fp16.

## 3. Estágio 2 — Compressão exata é impossível (`predictors.py`)

Implementamos a competição de preditores por super-bloco de 256 códigos, todos
invertíveis em Z₆₄ (reconstrução `w = (ŵ + e) mod 64`, provada por teste):

| id | preditor | custo cobrado |
|---|---|---|
| raw | 6 bits/código | teto garantido |
| prev | vizinho à esquerda | Rice(resíduo) + 6 bits header |
| up | vizinho da linha de cima | idem |
| avg | ⌊(esq+cima)/2⌋ (estilo PNG) | idem |
| submean | 16 médias de sub-bloco a 6 bits | idem + 96 bits |

Custo por bloco: `min_f [rice(E_f) + 3 bits(id) + 3 bits(k)]`, com
`rice(E) = min_k Σ((zigzag(e) >> k) + k + 1)` — custo **alcançável** por um
codec real, não só entropia. Side data: subescalas delta+Rice, escala fp16
delta+entropia.

**Resultado no modelo real** (2,52 mi blocos amostrados, estável em 4 casas
contra amostra 8× menor):

| Métrica | Valor |
|---|---:|
| `raw` vence | **99,15%** dos blocos |
| Entropia dos códigos | 5,789 bits |
| Entropia do resíduo vencedor | 5,790 bits (≈ idêntica!) |
| Teto absoluto (rANS perfeito + side data) | **6,35 bits/peso = 24,2 GB** |
| Redução máxima possível | **3,2%** |

Interpretação: resíduo ≡ códigos crus significa que **não existe correlação
espacial entre pesos vizinhos** — a quantização Q6 já removeu a redundância.
Dicionário global, UVᵀ e afins não mudam isso (se vizinhos imediatos não se
predizem, blocos distantes menos ainda). Controle negativo: códigos gaussianos
i.i.d. sintéticos dão o mesmo perfil (6,56 → 5,95 bits).

**Decisão de pesquisa: abandonar compressão, atacar residência.**

## 4. Estágio 3 — Residência: a anatomia MoE é a alavanca (`residency.py`)

Inventário do GGUF (lido do cabeçalho, sem carregar o arquivo):

| Grupo | Tamanho | Papel |
|---|---:|---|
| Experts (`ffn_{up,gate,down}_exps`) | **23,78 GB (94,8%)** | 48 camadas × 128 experts × **3,87 MB** |
| Atenção + routers + normas | 0,794 GB | sempre residente e percorrido no decode |
| Embedding | 0,255 GB | residente; só uma linha é lida por token |
| Output | 0,255 GB | residente; a matriz completa participa dos logits de cada token |

Por token, só **8 de 128** experts ativam por camada:

```
W_experts = 48 × 8 × 3,87072 MB = 1,486 GB/token
W_dense   = 0,744 GB (atenção) + 0,050 GB (routers)
          + 0,255 GB (output) + normas = 1,050 GB/token
W_total   ≈ 2,536 GB de pesos percorridos por token
```

### 4.1 As equações do estudo

Com orçamento B, o cache de experts tem `C = B − densos − overhead`:

```
hit LRU (aproximação de Che, IRM):  resolve Σᵢ(1−e^{−pᵢT}) = m;  hit = Σᵢ pᵢ(1−e^{−pᵢT})
hit pinning (top-m fixo):           hit = Σ_{i≤m} pᵢ,  p = Zipf(s, 128)
tok/s (modelo simplificado) = 1 / (W·hit/BW_ram + W·(1−hit)/BW_ssd)
tok/s (overlap ideal) = 1 / max(T_compute, T_io)
```

Essas duas últimas expressões eram um **upper bound**, não um modelo suficiente
do runtime. Elas omitiam a projeção de saída/router, o custo dos kernels
pequenos e a cadeia causal `atenção → router → rota exata → fetch`. A
revalidação usa a linha do tempo medida; não infere tok/s apenas da banda de
RAM/SSD.

Com B = 15 GB → C = 12,2 GB = 51% dos experts (65,6 por camada):

| Roteamento | hit LRU | hit pinning |
|---|---:|---:|
| uniforme (pior caso) | 51% | 51% |
| Zipf 1,0 | 82,5% | 87,6% |
| Zipf 1,2 | 89,3% | 92,6% |

O skew deixou de ser parâmetro desconhecido na revalidação: no fixture de 513
IDs/512 passos roteados, `s=1,37552`, hit estático `0,95085`, Che `0,91616` e
hit real com pinning global 0,75 `0,95194`.
As linhas Zipf 1,0/1,2 acima permanecem como cenários históricos do modelo.

## 5. Medições que definem o design (`interceptor.py`, `iostress.py`)

### 5.1 Medição original do SSD (posteriormente invalidada para aceite)

| queue depth | GB/s |
|---:|---:|
| 1 (= page fault de mmap) | 3,19 |
| 2 | 6,80 |
| 4 | 8,42 |
| **8** | **8,65** |

Esses 8,65 GB/s incluíam páginas previamente residentes: `F_NOCACHE` impede
popular o cache, mas não invalida páginas que já estavam quentes. A decisão de
usar `pread` paralelo continua válida; para aceite, porém, vale a revalidação
controlada por clone frio da seção 9.1: cerca de **4,7 GB/s** nesta máquina.

### 5.2 macOS ignora `madvise(MADV_DONTNEED)` em páginas file-backed

Medido: RSS estourou o orçamento (12,2 GB com budget de 8). **Decisão: a
garantia dura de RSS é `munmap`/buffers próprios**, não advice.

### 5.3 Interceptador no arquivo real (LRU por expert, RSS imposto)

| Loader | Budget | Roteamento | hit | pico RSS | IO tok/s |
|---|---:|---|---:|---:|---:|
| mmap | 15 GB | Zipf 1,0 | 72,9% | 12,16 GB | 2,8 |
| mmap | 15 GB | uniforme | 44,0% | 11,76 GB | 1,0 |
| pread×8 frio | 15 GB | Zipf 1,0 | 72,9% | 8,5 GB | **7,3** |
| pread×8 frio | 15 GB | uniforme | 44,0% | 12,4 GB | **4,3** |
| pread×8 + pipeline | 15 GB | Zipf 1,0 | 70,7% | 12,6 GB | 8,0 |

Esta foi a interpretação original. No ensaio controlado, Python e Rust ficaram
próximos do mesmo teto físico (~4,7 GB/s); portanto não existe uma lacuna de
2,7× “reservada” ao Rust. A vantagem medida no replay completo foi 1,266×.
Bit-exatidão dos slices de expert provada por teste (ladrilhamento sem
gaps/sobreposição + comparação byte a byte).

### 5.4 Banda de RAM medida (M4 Pro)

- Leitura streaming 1 thread: 38,1 GB/s
- **Matvec BLAS multi-core (formato do decode): 188,5 GB/s**
- Kernel Rust Q6_K×Q8_K na matriz `output.weight` de 255,252 MB: **176,0
  GB/s** em uma rodada limpa; o repack GGML Q6_Kx8 lossless fez 167,2 GB/s.
- Na `attn_q.weight` de 6,881 MB, repetida quente, o Rust fez ~107 GB/s. Essa
  matriz cabe no cache e não é um teste de DRAM; portanto não deve ser
  comparada diretamente com os 188,5 GB/s do BLAS como gate universal.

O repack x4/x8 foi provado lossless e numericamente exato no microbenchmark,
mas ficou mais lento nos shapes testados e não foi promovido ao decoder.

## 6. A lei da união MoE — a matemática nova do estudo (`plan40.py`)

Batch em MoE **não** amortiza como em modelo denso. B tokens num passo ativam
a união dos experts:

```
U(B) = n · (1 − (1 − k/n)^B)          experts únicos por camada
U(1)=8   U(4)=29,6   U(8)=51   U(16)=79   U(32)=110   U(∞)=128

T(B)  = max( (D + U·s·L)/BW_ram ,  U·s·L·(1−hit)/BW_ssd ) + T_sync
tok/s = B / T(B)
```

Só a leitura densa (0,79 GB) é compartilhada de graça. Corolários modelados e
depois confrontados com o trace real:

1. **Decodificação especulativa perde para batch puro em MoE.** A verificação
   de γ tokens paga U(γ+1) experts, mas aceita só τ = (1−a^{γ+1})/(1−a) < γ+1
   tokens. Modelado com a=0,75: sempre abaixo do batch equivalente. (Em modelos
   densos ela venceria — o custo de verificação lá é ~constante.)
2. **Existe rota de pesquisa exata ainda aberta:** batching consciente de
   roteamento — agrupar streams que compartilham experts no mesmo passo reduz
   o U(B) efetivo abaixo da lei da união. O trace real agora existe e o planner
   offline mede o limite; ainda faltam previsão de rota e executor multistream.

## 7. Projeção original por máquina (não é resultado de aceite)

| Máquina | RAM ef. | SSD | cache | hit* | single | 40 tok/s? |
|---|---:|---:|---:|---:|---:|---|
| M4 Pro 24 GB | 188 GB/s | 8,6† | 12,2 GB (51%) | 88% | **43** | projeção |
| i5 DDR5 24 GB | 60 | 6,0 | 12,2 GB | 88% | 25 | projeção: batch 16 → 50 |
| i5 DDR5 16 GB | 60 | 6,0 | 11,2 GB (47%) | 86% | **25** | projeção: batch 16 → 45 |
| i5 DDR4 24 GB | 35 | 3,0 | 12,2 GB | 88% | 15 | projeção: batch 32 → 37 |
| i5 DDR4 16 GB | 35 | 3,0 | 11,2 GB | 86% | 14 | projeção: batch 32 → 33 |

\* pinning, Zipf 1,0 (conservador para MoE reais).

† Banda original contaminada por page cache. Com 4,7 GB/s frios e custos reais
do decoder, esta linha não constitui uma previsão válida de throughput.

**Limite físico honesto:** em i5, 40 tok/s para um único stream é impossível em
Q6-30B por banda de RAM (~2,536 GB/token ÷ 35–60 GB/s), com o modelo inteiro em
RAM ou não. O modelo projeta 14–25 tok/s single e 33–50 tok/s agregado; isso não
foi entregue nem medido em i5.

**Baseline histórico não revalidado** (mmap cego estilo llama.cpp): M4 Pro ~1–5 tok/s
instável; i5 16 GB não roda em RAM e faz <1–2 tok/s paginando. A diferença vem
de 4 decisões, não de mágica: granularidade de expert (não página de 4 KB),
pinning (não LRU cego do kernel), pread paralelo (não fault serial), IO
sobreposto ao compute.

---

## 8. Especificação do runtime (implementado parcialmente)

### 8.1 Arquitetura

```
┌────────────────────────────────────────────────────────────┐
│ bymesh-moe-runtime (Rust)                                  │
│                                                            │
│  ┌──────────┐   ┌───────────────┐   ┌───────────────────┐ │
│  │ GGUF     │   │ ExpertCache   │   │ Decode pipeline    │ │
│  │ header + │──▶│ pin global +  │◀──│ camada L:          │ │
│  │ expert   │   │ LRU/RAII      │   │  attn ── router    │ │
│  │ map      │   │ buffers Arc   │   │            │       │ │
│  └──────────┘   │ (teto duro)   │   │ submit misses      │ │
│                 └──────┬────────┘   │  hits ──┐   │      │ │
│  ┌──────────┐          │            │  up/gate DAG → down│ │
│  │ IoPool   │◀─────────┘            └───────────────────┘ │
│  │ pread ×8 │                        ┌───────────────────┐ │
│  │ F_NOCACHE│                        │ Batch planner      │ │
│  └──────────┘                        │ (offline hoje)     │ │
│                                      └───────────────────┘ │
│  Telemetria: trace de roteamento [[camada, expert],...]    │
└────────────────────────────────────────────────────────────┘
```

### 8.2 Componentes e regras (cada uma ancorada numa medição)

1. **ExpertMap** — parse do cabeçalho GGUF; slice de expert = 3 spans
   (up/gate/down) por camada; validar ladrilhamento exato (teste já existe em
   Python como referência: `test_interceptor.py`).
2. **IoPool** — N threads (default 8) de `pread` com `F_NOCACHE` (macOS) /
   `posix_fadvise` (Linux), lendo para buffers próprios.
   Meta revisada: paridade (±10%) com `iostress.py` no mesmo clone frio.
   Nunca mmap para experts.
3. **ExpertCache** — orçamento configurável e contabilidade de payload residente
   + bytes in-flight. O pinning escolhe globalmente os top-N pares
   `(camada, expert)` por contagem, que é o knapsack exato porque todos os
   slices têm o mesmo tamanho; a fração medida/default é 0,75. O restante usa
   LRU. Fetch de demanda é um guard RAII: drop, erro ou cancelamento drenam a
   leitura e liberam reserva/proteção. Payload com `Arc` ainda em uso nunca é
   selecionado como vítima nem subtraído do teto.
4. **Pipeline por camada** — `attn(L) → router(L) → submit misses(L)`. Projeções
   `up/gate` dos hits começam enquanto o SSD trabalha; cada `down` é liberado
   assim que seu próprio par termina. Misses são injetados no mesmo DAG quando
   chegam. O prefetch pinned de L+1 continua best-effort/opt-in porque ficou
   neutro no trace de ~95% hit.
5. **Batch scheduler/planner** — backpressure, timeout, deadline, fairness e
   minimização da união estão implementados; ainda não existe executor de
   decode multistream que materialize o batch planejado.
6. **Kernel Q6 matmul** — dequant Q6_K em registradores, tile NEON de quatro
   linhas e ativação Q8_K reutilizada; nunca materializa os 25 GB em f32. O
   repack GGML permanece apenas como benchmark opcional porque foi mais lento.
7. **Atenção GQA** — dois query heads que compartilham K/V são processados em
   par, reutilizando a carga da chave e preservando bit a bit a ordem de
   acumulação de cada head.
8. **Telemetria** — logar `[[camada, expert], ...]` por token (JSONL). Isso
   alimenta: (a) medição do skew real (já concluída),
   (b) re-ranking do pinning, (c) `interceptor.py --trace-in` para replay.

### 8.3 Fases de desenvolvimento com critérios de aceite

| Fase | Entrega | Critério (medível pelos scripts deste lab) |
|---|---|---|
| 0 | Crate `bymesh-moe-runtime`, ExpertMap + testes | slices bit-exatos vs `test_interceptor.py` |
| 1 | IoPool pread paralelo | paridade ±10% com `iostress.py` no mesmo clone frio |
| 2 | ExpertCache LRU + RSS duro | mesmo trace/bytes/hit da referência; RSS ≤ budget; velocidade reportada sem multiplicador artificial |
| 3 | Kernel Q6 matvec + decode single-stream | diferença de PPL ≤0,5% contra llama.cpp nos mesmos IDs/BOS/config; trace gerado; pesos Q6 bit-exatos |
| 4 | Medir skew real; ativar pinning global | hit ≥ Che(s_real); gate histórico de 30 tok/s ficou reprovado |
| 5 | Overlap de demanda + DAG | qualidade idêntica e teto duro; gate histórico de 40 tok/s ficou reprovado |
| 6 | Batch scheduler | i5 DDR5 16 GB: ≥ 40 tok/s agregado (batch ≤ 16) |
| 7 (pesquisa) | Batching consciente de roteamento; rANS −3,2% opcional | i5 DDR4: empurrar 33 → 40 |

### 8.4 Riscos conhecidos e resposta

| Risco | Evidência | Mitigação |
|---|---|---|
| Skew real < 1,0 | refutado no trace: `s=1,37552` | continuar medindo por domínio/prompt; não extrapolar um fixture para toda carga |
| Um único GB/s do Q6 esconde shapes diferentes | `output.weight` 176 GB/s; `attn_q` quente ~107 GB/s | medir por shape e aceitar pelo decode/PPL completo, não por um microbenchmark cache-hot |
| SSD do usuário lento (gen3) | modelado (3 GB/s) | `iostress.py` na instalação → `plan40.py` ajusta budget/batch automaticamente |
| Linux vs macOS (madvise/F_NOCACHE) | medido só macOS | abstração de IO com O_DIRECT/posix_fadvise; buffers próprios tornam o SO irrelevante para RSS |

## 9. Reprodutibilidade — os 6 comandos do estudo

```bash
# 1. orçamento teórico
python3 analyze.py budget --source-bytes 25086562304 --target-bytes 15000000000 --parameters 30532122624
# 2. teto de compressão exata (resultado C: 3,2%)
python3 predictors.py <modelo.gguf> --max-bands 16
# 3. matemática de residência
python3 residency.py <modelo.gguf> --budget-gb 15
# 4. banda real do SSD da máquina
python3 iostress.py <modelo.gguf> --depths 1,2,4,8
# 5. prova de RSS + IO no arquivo real
python3 interceptor.py <modelo.gguf> --budget-gb 15 --loader pread --workers 8 --nocache --pipeline
# 6. planner de 40 tok/s por hardware
python3 plan40.py --zipf 1.0
# testes Python: python3 -m unittest discover -s . -p 'test_*.py'
```

## 9.1 Revalidação controlada — 14/07/2026

Esta seção é a fonte de verdade e substitui os ✓ e números de performance
anteriores. Nas fases 1–2, cada processo recebeu um clone APFS novo do GGUF e o
clone foi removido após a medição. A fase 2 usou exatamente o mesmo trace JSONL
de 64 tokens nos dois runtimes. As fases 3–5 usaram o GGUF original com
`F_NOCACHE` e IDs de token fixos. A rodada de 15 GB foi acompanhada para
confirmar residência estável; as rodadas de 18 GB foram testes operacionais no
desktop em uso e a pressão/compressão é parte explícita do resultado, não uma
estimativa do kernel isolado.

| Fase/gate | Medição revalidada | Estado |
|---|---|---|
| 0 — mapa/bytes | densos 1,304858624 GB; experts 23,781703680 GB; 48×128 slices de 3,870720 MB; 128/128 amostras bit-exatas | **APROVADO** |
| 1 — banda fria | repetição em clone APFS novo: Rust 4,71 GB/s; referência Python 4,78016 GB/s | **APROVADO por paridade**; o limiar histórico ≥8 GB/s era inválido |
| 2 — teto/cache | payload pico 12,193 GB e RSS 14,536 GB no aceite de 15 GB; reserva inclui resident+in-flight; guards RAII e leases testados | **APROVADO** para budget/RSS de 15 GB |
| 2 — velocidade | Rust 10,42 tok/s; Python 8,232 tok/s; razão 1,266× | **REPROVADO** no gate histórico ≥2×; o gate não é fisicamente compatível com a banda fria corrigida |
| 3 — kernel Q6_K×Q8_K | tile4; `output.weight` streaming 176,0 GB/s; matriz `attn_q` cache-hot ~107 GB/s; GGML x8 exato porém mais lento | kernel de produção **APROVADO pelo decode**; gate único “60% BLAS” retirado por misturar shapes/cache |
| 3 — bytes/rotas/logits | slices Q6_K servidos sem reescrita; no BOS, top-5 na mesma ordem e sobreposição 9/10 no top-10 contra `llama.cpp`; fingerprints da camada 0 coincidem na precisão exibida | **APROVADO** para preservação e saneamento; logits completos não são bit-exatos |
| 3 — perplexidade longa | 512 alvos idênticos: Rust NLL 1392,507918995/PPL 15,176406671; `llama.cpp` NLL 1390,869775785/PPL 15,127927378; diferença de PPL +0,3204622% | **APROVADO** no limite ≤0,5% |
| 4 — skew/cache | trace real: `s=1,37552`, hit estático 0,95085, Che 0,91616; com pinning global 0,75, hit real 0,95194 | **APROVADO** para skew/hit |
| 4/5 — 15 GB | baseline controlado 16,869 → candidato final **18,504 tok/s** (+9,7%); 54,04 ms/token; cache 12,193 GB; RSS 14,536 GB | qualidade/RSS **APROVADOS**; 30/40 tok/s **REPROVADOS** |
| 5 — overlap/DAG | fetch de demanda assíncrono + jobs `up/gate/down`; em A/B adjacente, overlap ocultou só ~2,4 ms do estágio; telemetria separa I/O wall de stage wall | implementação **APROVADA**; benefício limitado pela rota causal por camada |
| 5 — 18 GB | hit 0,96956; demanda 23,166 GB; cache 15,193 GB; 13,496 tok/s (melhor de 2); rodada monitorada 11,516 tok/s | memória/qualidade **APROVADAS**; compressor torna throughput pior neste Mac |
| 6 — scheduler | scheduler union-aware com backpressure, timeout, deadline e fairness testado; lookahead 64 reduziu a soma das uniões em 1,061% no trace final | **PARCIAL**: planner aprovado; sem executor batch e sem i5 medido |
| 7 — pesquisa | lookahead offline de todos os 513 pedidos reduziu a soma das uniões em 21,494% | **PENDENTE/limite superior**: usa rotas futuras conhecidas; rANS opcional e execução online não implementados |

O fixture longo tem 513 IDs, 512 previsões, BOS explícito `151643` e SHA-256
`69634ebe2ee0d2221e4c7f82fe9ce412c6a652b91c484d65ac60c1162acff009`.
O comparador usa `llama.cpp` no commit
`6eddde06a4f25d55d538b5d15628dcc2b6882147`, CPU/Accelerate, Metal e repack
desativados, KV f32, flash attention off e contexto exato de 512 células. A
repetição com contexto 1024 produziu exatamente o mesmo NLL/PPL.

A correção que fechou o gate reproduz a ordem NEON de
`ggml_vec_dot_f32`: quatro acumuladores FMA para o Q·K de 128 dimensões e a
mesma árvore de redução do `llama.cpp`. O teste de bits usa um vetor cujo
resultado foi obtido diretamente do símbolo exportado desse checkout. Além da
PPL, o microbenchmark de atenção em contexto ~512 caiu de 0,173 para
0,124–0,132 ms/chamada nas repetições finais.

O gate “Rust ≥2× Python” da fase 2 não mede mais apenas o runtime: com ambos
próximos da mesma banda física fria, ele exige que a implementação Python fique
artificialmente abaixo de 50% do disco. O cache e o RSS continuam válidos, mas
o critério correto é paridade de trace/bytes e utilização da banda disponível.

No melhor regime desta CPU, seis performance threads evitam a regressão causada
pelos efficiency cores. O conjunto final combina tile4, atenção GQA em pares,
pinning global 0,75, fetch de demanda assíncrono e agenda DAG. Na rodada limpa
de 15 GB: atenção 13,966 ms/token, I/O de demanda wall 22,000 ms/token, estágio
MoE sobreposto 33,478 ms/token e logits 1,359 ms/token. `I/O wall` e `stage
wall` se sobrepõem e não podem ser somados. Num checkpoint durante essa rodada,
o processo tinha ~13,8 GB realmente residentes e o compressor permaneceu
estável em ~1,36 GB; 15 GB não apresentou o thrashing visto em 18 GB.

O prefetch pinned L+1 permaneceu opt-in: no trace anterior de 95% hit apenas 7
batches/31 MB foram antecipados e o efeito ficou dentro do ruído. A agenda em
duas ondas também permaneceu experimental porque piorou o compute em 4,1%. O
DAG atual é diferente: não impõe uma segunda barreira e libera o `down` de cada
expert individualmente.

O hard cap foi revalidado também nos caminhos excepcionais. Um guard RAII
limpa fetch de demanda abandonado/all-hit, erro de I/O libera a reserva, payload
com `Arc` externo não pode ser evictado/descontado, e panic de job DAG vira um
evento de erro em vez de prender o coordenador. Em pool Rayon de uma thread, o
decoder cai no caminho sem coordenador bloqueante.

No scheduler, lookahead 64 e `max_bypass=3` são uma simulação operacionalmente
plausível: união total 60.890 → 60.244. Lookahead 513 e bypass irrestrito dão
60.890 → 47.802, mas constituem um upper bound offline, não throughput medido.

## 10. Conclusão

O estudo refutou a compressão exata relevante (teto de 3,2%) e validou a
alavanca de residência: slices Q6_K originais, cache com teto duro incluindo
bytes in-flight e processo abaixo de 15 GB. O skew deixou de ser incógnita e foi
favorável (`s=1,37552`, hit 95,194%). A fase 3+ elevou o aceite controlado de
16,869 para **18,504 tok/s**, preservando exatamente a NLL/PPL do runtime. O
gate contra `llama.cpp` passou com diferença de PPL de +0,3204622%.

**O alvo de 40 tok/s single-stream não foi atingido.** Ele exige 25 ms/token;
a melhor rodada de 15 GB ainda gastou 54,04 ms/token. Em um A/B adjacente sem
overlap, atenção (~14,5 ms), compute MoE DAG (~14,8 ms), logits (~1,4 ms) e
restante (~3,2 ms) já somaram ~33,9 ms sem contar SSD. Mesmo com 100% de hit,
os kernels atuais limitariam o runtime a ~29,5 tok/s. Mais cache ou 18 GB,
isoladamente, não fecha essa diferença.

Em 15 GB foram lidos 36,574 GB/512 = 71,43 MB de misses por token. A 4,71
GB/s, o piso ideal do SSD seria ~15,2 ms/token; o wall medido ficou em 22,2 ms.
O overlap ocultou apenas ~2,4 ms no A/B controlado, porque a rota exata só
existe depois de `atenção → router`. Em 18 GB, o hit subiu para 96,956% e os
misses caíram para 45,25 MB/token, mas as duas repetições ficaram mais lentas:
13,496 e 11,516 tok/s. Na repetição monitorada, páginas ocupadas pelo compressor
saltaram de ~0,76 para ~12,7 GB; o processo apareceu com apenas 6,4–8,7 GB
fisicamente residentes enquanto o cache contabilizava 15,193 GB lógicos,
acompanhado de milhões de compressões/descompressões. Isso explica a piora
simultânea de atenção, MoE e logits. O ensaio prova qualidade e teto de 18 GB,
não benefício de velocidade.

Para chegar honestamente a 40, o próximo backend precisa mirar atenção em
~7–8 ms, experts em ~10–11 ms e o restante em ~3–4 ms, escondendo de fato os
~9–15 ms de I/O. Isso aponta para kernels Q6 fused em Metal/AMX equivalente,
KV contíguo por grupo e fetch por expert com buffers compartilhados, sem cópia
extra na RAM unificada. A alternativa é um executor batch multistream: ele
pode buscar 40 tok/s **agregados**, mas não deve ser reportado como 40 tok/s
single-stream. O planner offline atual não é evidência desse throughput.

O aceite futuro permanece: três repetições resfriadas de `generate` ou
`perplexity`, batch 1, logits em todos os tokens, média ≥40 tok/s, RSS ≤15 GB
(e um ensaio separado ≤18 GB), Q6_K verificado byte a byte e diferença de PPL
≤0,5%.
