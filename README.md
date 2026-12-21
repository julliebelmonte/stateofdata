# State of Data Brasil — Desigualdades de Gênero (2021–2025)

Análise longitudinal das cinco edições (2021–2025) do **State of Data Brasil**, investigando como gênero se relaciona com remuneração, senioridade e acesso a cargos de liderança no mercado de dados brasileiro, e se o uso de IA generativa muda esse quadro. O projeto combina EDA, inferência estatística, modelagem preditiva com avaliação de equidade (Fairlearn) e explicabilidade via SHAP.

Este repositório é a base computacional da dissertação *Desigualdades de gênero na ciência de dados: um pipeline computacional baseado em aprendizado de máquina e IA explicável* (PPGCC/CEFET-RJ).

> Os resultados são **associativos e observacionais**: o *survey* é de participação voluntária, cada edição é respondida por pessoas diferentes e nenhum teste ou modelo aqui estabelece causalidade.

---

## Perguntas de Pesquisa

**P1 — Comportamental (2023–2025):** homens e mulheres adotam ferramentas de IA generativa de formas diferentes? Em que tipo de uso e em que contextos?

**P2 — Estrutural (2021–2025):** a composição de cargos, a distribuição salarial e o acesso à senioridade e à liderança mudaram ao longo dos cinco anos, e essa mudança afeta os gêneros de forma distinta?

---

## Início rápido

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab state_of_data_genero.ipynb      # Run All
```

**Dados.** O notebook lê `data/state_of_data_2021.csv` … `data/state_of_data_2025.csv`. A edição de 2025 não vem das fontes públicas usadas nas edições anteriores: o CSV está no repositório [`tomorrow`](https://github.com/julliebelmonte/tomorrow) em `data/raw/state_of_data_2025.csv`. Copie-o para `data/state_of_data_2025.csv` antes de rodar.

**Reprodutibilidade.** Os resultados foram gerados com as versões de `requirements.txt`. **Não use pandas 3.x**: ele muda o tratamento de strings e de ausentes e altera os resultados da modelagem (por exemplo, o sinal do ΔF1 da ablação salarial). Com `scikit-learn==1.5.2`, `xgboost==2.1.4` e `SEED = 42`, uma nova execução reproduz as tabelas abaixo.

---

## Estrutura do Repositório

```
stateofdata/
├── data/
│   ├── state_of_data_2021.csv … state_of_data_2025.csv   # microdados brutos
│   ├── df_full.parquet           # base tratada completa (2021–2025)
│   ├── df_train.parquet          # treino: 2021–2024
│   └── df_test.parquet           # teste: 2025
├── figures/                      # gráficos exportados (PNG)
├── state_of_data_genero.ipynb    # notebook principal
├── resultados_estatisticos.xlsx  # tabelas dos testes H1–H6
├── equidade_consolidada.xlsx     # equidade por gênero (A e B, três alvos)
├── desempenho_global.xlsx        # acurácia e F1-macro globais no teste
├── requirements.txt              # versões fixadas
└── README.md
```

Os arquivos `.xlsx`, `.parquet` e as figuras são **gerados** pelo notebook.

---

## Visão Geral do Notebook

| Seção | Conteúdo |
|-------|----------|
| **0** | Imports, carregamento dos 5 anos, mapeamentos de colunas e categorias, engenharia das *features* de IA |
| **1** | Pré-processamento: harmonização, auditoria de categorias, construção da base e *split* temporal |
| **2** | EDA (Plotly) e **2.11**: figuras estáticas para o texto (matplotlib, 200 dpi) |
| **3** | Estatística inferencial: hipóteses H1–H6 |
| **4** | Modelagem preditiva: Modelo A vs. B, ablação, equidade e sensibilidade |
| **5** | Explicabilidade (SHAP): global, por gênero e *beeswarm* |

---

## Seção 0 — Configuração e harmonização

- **`COLUMN_MAPPING`** — normaliza os nomes de colunas entre as edições (os esquemas divergem). Há uma entrada por ano, inclusive 2025.
- **`IA_COLS_RAW`** — colunas brutas de IA generativa por ano (2023, 2024 e 2025).
- **`engenharia_ia()`** — cria 7 *features* binárias `ia_*`: não usa IA, IA gratuita, IA paga com recursos próprios, IA paga pela empresa, Copilot/IA para código, IA como prioridade alta da empresa e uso difuso na organização.
- **`FAIXA_SALARIAL_MAP / ORDEM`** — padroniza e ordena as 12 faixas (R$1k a R$40k+). A faixa "menos de R$1.000", nova em 2025, entra em R$1k–2k.
- **`CARGO_MAP`, `AREA_FORMACAO_MAP`, `REGIAO_MAP`, `SITUACAO_MAP`, `MODALIDADE_MAP`** — normalizações auxiliares.
- **Constantes:** `SEED = 42`, `ALPHA = 0.05`, `ANOS`, `ANO_TESTE = '2025'`, `ANOS_IA = ['2023','2024','2025']`, `ANOS_IA_TREINO = ['2023','2024']`.

### Harmonização da edição 2025

A edição de 2025 renumerou colunas e alterou categorias. O *pipeline* trata isso de forma explícita:

- **Falha ruidosa.** `build_year_dataframe` levanta `ColunaAusenteError` se uma coluna esperada não existir, em vez de descartá-la em silêncio.
- **Auditoria de categorias.** `auditar_categorias()` lista valores não mapeados de faixa salarial, escolaridade, nível e tempo de experiência antes do pré-processamento.
- **Categorias novas:** "Especialista/Staff+" (só 2025) fica fora do alvo de senioridade; "Pós-graduação" equivale a especialização *lato sensu*; "Outro" e "Prefiro não informar" em gênero são removidos (análise binária).
- **Deriva de significado.** A opção de IA para código passou a citar Copilot, Cursor e Claude Code, e a pergunta de uso gratuito passou a admitir múltiplas respostas. Os **níveis** de adoção de IA não são comparáveis entre anos; compara-se a diferença entre gêneros dentro de cada ano.

---

## Seção 1 — Pré-processamento

| Função | Papel |
|--------|-------|
| `build_year_dataframe(df_raw, year)` | seleciona e renomeia colunas para o esquema unificado; injeta as *features* de IA a partir de 2023 |
| `auditar_categorias(...)` | auditoria de categorias não reconhecidas |
| `preprocess(df)` | transformações por variável (tabela abaixo) |
| `criar_targets_salariais(df)` | versões agrupadas da faixa salarial |
| `run_pipeline(dfs_raw)` | executa tudo e exporta os `.parquet` |

| Variável | Transformação |
|----------|--------------|
| `genero` | mantém apenas "Masculino" e "Feminino" |
| `faixa_salarial` | texto padronizado, *Categorical* ordinal (12 faixas) |
| `faixa_salarial_3` / `_bin` | 3 classes (Baixa/Média/Alta) / binário (Alta ≥ R$12k vs. demais) |
| `nivel` | ordinal Júnior → Pleno → Sênior; gestores têm `nivel` ausente |
| `nivel_eda` | só para gráficos: `nivel`, com "Gestor" reconstruído a partir de `gestor == 1` |
| `gestor` | binário (1 = sim); ausências preservadas como NaN |
| `nivel_ensino` | ordinal (6 níveis) |
| `cargo` | consolidado via `CARGO_MAP` |
| `regiao` | normalizada; "Exterior" e "Prefiro não informar" ficam sem região (o registro permanece) |
| `situacao` | consolidada via `SITUACAO_MAP`; desempregados e apenas estudantes removidos |

**Desenho temporal.** Treino = 2021–2024 (15.796 registros); teste = 2025 (3.228). Base completa: 19.024 registros (4.335 mulheres, 14.689 homens). Para a ablação, usa-se a **coorte de IA**: treino 2023–2024, teste 2025, o que elimina a ausência estrutural das *features* de IA em 2021–2022.

---

## Seção 2 — EDA

Dez visualizações interativas (Plotly) e, na **seção 2.11**, as versões estáticas para publicação, salvas em `figures/`:

`fig_evolucao_genero`, `fig_senioridade_genero`, `fig_cargo_genero`, `fig_salarial_genero`, `fig_escolaridade_genero`, `fig_area_formacao_genero`, `fig_experiencia_genero`, `fig_modalidade_genero`, `fig_salarial_regiao`, `fig_ia_genero`.

Padrão dessas figuras: barras horizontais, os dois gêneros em todas (Feminino em vinho, Masculino em azul), percentual calculado dentro de cada gênero em cada ano.

---

## Seção 3 — Estatística Inferencial

Todos os resultados vão para `resultados_estatisticos.xlsx`. O critério de decisão é duplo: significância **e** tamanho de efeito.

| Hipótese | Teste | Efeito |
|----------|-------|--------|
| H1/H2 — gênero × senioridade / cargo e demais variáveis estruturais | Qui-quadrado | V de Cramér (com correção de viés) |
| H3 — diferença salarial | Mann-Whitney U (bicaudal), com robustez em 3 granularidades | *r* rank-biserial |
| H4 — senioridade/experiência × salário | Spearman + *z* de Fisher | ρ |
| H5 — tendência da participação feminina | Regressão logística + Cochran-Armitage | OR, IC 95%, McFadden R² |
| H6 — adoção de IA por gênero (2023–2025) | Qui-quadrado + IC de Wilson | V de Cramér, gap em pp |

---

## Seção 4 — Modelagem Preditiva

### Alvos centrais (`TARGETS_CENTRAIS`)

| Alvo | Tipo | Descrição |
|------|------|-----------|
| `gestor` | binário | ocupa cargo de gestão |
| `nivel` | multiclasse (3) | Júnior · Pleno · Sênior |
| `faixa_salarial_bin` | binário | Alta (≥ R$12k) vs. demais |

Os alvos `faixa_salarial` (12 faixas) e `faixa_salarial_3` entram apenas no experimento de sensibilidade (4.7).

### Modelos comparados

| Modelo | *Features* | Pergunta |
|--------|-----------|----------|
| **A** (*baseline*) | 9 estruturais | desempenho só com a estrutura do mercado |
| **B** | A + 7 de IA (`ia_*`) | a IA generativa acrescenta informação preditiva? |

### Estimador fixo

O estimador central é sempre o **XGBoost** (200 árvores), para que a diferença entre A e B seja atribuível às *features* e não ao algoritmo. Logistic Regression e Random Forest rodam apenas em validação cruzada estratificada de 5 *folds*, como **verificação de estabilidade**, e não como seleção de modelo.

### Ablação (4.5)

ΔF1 = F1(B) − F1(A) na coorte de IA, com IC 95% por *bootstrap* pareado (1.000 réplicas) e ΔGap M−F.

### Equidade (4.6)

Por gênero: F1-macro, precisão, *recall* e FNR; `Equal Opportunity Difference`, `Demographic Parity Difference` (Fairlearn) e gap de F1 (M−F). Também exporta o desempenho global (`desempenho_global.xlsx`).

### Vazamento por ramificação do questionário

A Parte 3 do questionário é exibida só a gestores e a Parte 4 só a não gestores. Por isso, para o alvo `gestor`, seis das sete *features* de IA, além de `nivel` e `cargo`, são excluídas (a taxa de resposta delas funcionaria como *proxy* do alvo). Só `ia_org_uso_difuso`, construída a partir das duas partes, é mantida. No alvo salarial, que mistura os dois grupos, as *features* respondidas por só um grupo permanecem e podem carregar informação sobre o papel do respondente (ver limitações).

---

## Seção 5 — Explicabilidade (SHAP)

- **5.1 SHAP global:** `TreeExplainer` sobre a coorte de IA, amostra de até 200 observações, agregação por variável original (média do valor absoluto entre classes) e normalização para soma 1; as *features* de IA aparecem em laranja.
- **5.2 SHAP por gênero:** *ranking* separado para homens e mulheres e correlação de Spearman entre os dois rankings.
- **5.3 Modelo A vs. B:** painéis lado a lado.
- **5.4 *Beeswarm* por gênero:** gráficos de enxame (amostra de 400) para senioridade e faixa salarial.

---

## Principais resultados (execução com a edição 2025)

| Item | Resultado |
|------|-----------|
| Participação feminina | 18,5% (2021), 24,2%, 23,6%, 23,7%, 21,9% (2025) |
| H3 — diferença salarial | significativa em todos os anos; *r* entre 0,11 e 0,14 (pequeno) |
| H4 — trajetória × salário | ρ forte para ambos (senioridade ≈ 0,72; experiência ≈ 0,63–0,64); sem diferença entre gêneros (Fisher) |
| H5 — tendência temporal | OR = 1,026 (IC 95% 0,999–1,054; p = 0,061): não significativa |
| H6 — IA | maiores diferenças em IA paga com recursos próprios e uso difuso na organização |

**Ablação (coorte de IA, teste 2025)**

| Alvo | F1 A | F1 B | ΔF1 | IC 95% |
|------|------|------|-----|--------|
| Gestor/a | 0,662 | 0,657 | −0,005 | [−0,017; +0,007] |
| Senioridade | 0,603 | 0,620 | +0,016 | [+0,0004; +0,033] |
| Alta remuneração | 0,780 | 0,789 | +0,009 | [−0,005; +0,022] |

**Equidade (split completo, teste 2025):** em senioridade o F1 é menor para mulheres (A: 0,595 vs. 0,635; B: 0,598 vs. 0,623); em gestor e alta remuneração não há desvantagem feminina, mas o subgrupo feminino do teste é pequeno (493–696) e as métricas não têm IC.

---

## Limitações

- *Survey* voluntário, com autosseleção; cortes transversais repetidos, sem trajetórias individuais.
- Gênero binário; sem recortes interseccionais (raça, classe).
- Faixas salariais **nominais**, sem correção pela inflação: comparações entre gêneros dentro do ano são válidas; o nível de renda entre anos não.
- As perguntas sobre IA mudaram de enunciado em 2025; compare diferenças entre gêneros, não níveis entre anos.
- No alvo salarial, *features* de IA respondidas só por gestores ou só por não gestores funcionam em parte como indicador de papel.
- ΔF1 e gaps de equidade dependem de subgrupos femininos pequenos; os gaps de equidade não têm IC.

---

## Citação

Se usar este código, cite a dissertação (BELMONTE DE AGUIAR, J. *Desigualdades de gênero na ciência de dados: um pipeline computacional baseado em aprendizado de máquina e IA explicável*. Dissertação de Mestrado, PPGCC/CEFET-RJ, 2026/2027) e o *State of Data Brasil* (Data Hackers e Bain & Company).
