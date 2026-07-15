# Validação da proposta recebida

> Registro da validação matemática inicial. A execução posterior no GGUF real
> e o aceite do runtime estão consolidados em
> [ESTUDO_RUNTIME_Q6_15GB.md](ESTUDO_RUNTIME_Q6_15GB.md), seção 9.1.

## Resultado matemático para o caso do relatório

Dados usados no relatório do projeto:

| Item | Valor |
|---|---:|
| Tensor storage Q6 | 25.086.562.304 bytes |
| Parâmetros | 30.532.122.624 |
| Alvo decimal | 15.000.000.000 bytes |
| Fração que pode permanecer | 59,79% |
| Redução necessária | 40,21% |
| Orçamento final | 3,929 bits/parâmetro |
| Q6_K real | 210 bytes / 256 valores = 6,5625 bits/valor |

Se “15 GB” significar 15 GiB, o orçamento sobe para aproximadamente 4,205
bits/parâmetro, mas a RAM ainda precisa incluir decoder, tabelas, índices e
cache. Para uma meta de RSS de 15 GB, o arquivo compactado teria de ficar
abaixo de 15 GB.

## Correções técnicas aplicadas

1. O texto trata Q6 como seis bits crus. O Q6_K usado pelo ByMesh tem blocos
   de 256 valores e 210 bytes: 192 bytes de códigos empacotados, 16 bytes de
   subescalas e 2 bytes de escala `fp16`.
2. Entropia dos códigos Q6 sozinha não prova compressibilidade do bloco. Uma
   representação exata também precisa preservar escalas, padding, índices,
   tabelas e metadados.
3. “Bit a bit” do payload GGUF é uma exigência mais forte que reconstruir os
   mesmos valores numéricos. O analisador mede o payload estruturado, mas não
   descarta nenhuma parte como se fosse irrelevante.
4. O script não chama uma redução de entropia de “compressão realizada”: ele
   a marca como limite inferior. Codec, overhead e velocidade do decoder ainda
   precisam ser implementados e medidos.

## Estágio 2: competição de preditores (predictors.py)

A proposta dos preditores por bloco foi implementada com quatro correções:

1. **Custo alcançável, não só entropia.** Entropia por bloco é otimista
   demais (ignora o custo do modelo). Cada bloco paga o custo exato de um
   código de Rice — implementável em SIMD/Metal com shifts — mais 6 bits de
   cabeçalho (id do preditor + parâmetro k). rANS estático só melhora isso.
2. **Preditores 2D exigem geometria.** `up` e `avg` usam as dimensões do
   tensor (ne[0] = comprimento da linha) para prever pelo vizinho da linha
   de cima, não pelo símbolo anterior do stream.
3. **Resíduo modular validado por teste.** `w = (ŵ + e) mod 64` com
   `e ∈ [−32, 31]` é bijetivo; o teste `ExactnessTests` prova o roundtrip,
   o zigzag bijetivo e o custo de Rice contra codificação manual.
4. **Side data contabilizada.** Subescalas int8 delta-codificadas (Rice) e
   escala fp16 delta-codificada entre blocos entram no total; nada é tratado
   como descartável.

Preditores caros da proposta (dicionário global, UVᵀ) ficam para um estágio
3 — só valem a pena se o estágio 2 mostrar resíduo estruturado no GGUF real.

### Controle negativo medido

Códigos gaussianos i.i.d. (σ≈8), 4096×1024: 6,5625 → 5,951 bits/peso
(redução de 9,3%; entropia teórica dos resíduos 5,13 bits). Vencedores:
submean 63%, avg 37%. Conclusão: sem correlação espacial real no modelo,
15 GB (3,93 bits/peso) é inalcançável por esta família; a decisão A/B/C do
plano só pode ser tomada rodando `predictors.py` no GGUF de 25 GB real.

## Teste executado

O laboratório inclui um GGUF mínimo sintético com um bloco Q6_K zerado, além de
testes de orçamento, extração dos 256 códigos e resíduo modular. O teste é
reprodutível com:

```bash
python3 -m unittest discover -s bymesh-weight-lab -p 'test_*.py' -v
```

O GGUF real foi disponibilizado posteriormente e medido: `raw` venceu em
99,15% dos blocos, o teto exato ficou em 6,35 bits/peso (redução máxima de
3,2%) e a hipótese de chegar a 15 GB por compressão foi refutada. A suíte
Python final tem 26 testes aprovados; resultados de cache, decoder e
performance pertencem ao estudo consolidado, não a este registro inicial.
