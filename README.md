# TP2 — Transferência de Aprendizado com DINOv2 para Detecção de Câncer de Mama em Mamografias

**Grupo G6 — Tópicos Especiais em Sistemas de Informação**  
UniCatólica Quixadá

**Integrantes:**
- Adrian Lucas Pinheiro Silva
- Igor Holanda Costa
- Marcos Felipe Arruda Lima
- Pedro Victor da Silva Lima

---

## Descrição

Este repositório contém os notebooks e pipeline de treinamento desenvolvidos para o [RSNA Screening Mammography Breast Cancer Detection Challenge (2023)](https://www.kaggle.com/competitions/rsna-breast-cancer-detection). O objetivo foi avaliar a transferência de aprendizado para detecção de câncer de mama, comparando ResNet-50, DINOv2 e RAD-DINO sob diferentes regimes de ajuste fino e políticas de aumento de dados.

**Melhor resultado obtido:** DINOv2 com ajuste dos dois últimos blocos → AUC-ROC **0,707 ± 0,018** (média de 3 sementes, teste interno).

---

## Estrutura do Repositório

```
├── Notebooks/
│   ├── Marco-1/
│   │   └── tp2-marco1.ipynb              # Exploração dos dados e pipeline base
│   └── Marco-2/
│       ├── tp2-marco2-sessao1.ipynb      # Treinamento — comparação de modelos
│       ├── tp2-marco2-sessao2.ipynb      # Treinamento — regimes de ajuste fino
│       ├── tp2-marco2-sessao3.ipynb      # Treinamento — políticas de aumento
│       └── tp2-marco2-sessao4.ipynb      # Explicabilidade (Grad-CAM, Integrated Gradients)
└── README.md
```

---

## Metodologia

### Dados
- Dataset: RSNA Screening Mammography Challenge 2023
- 54.706 imagens DICOM, 11.913 pacientes, 1.158 positivas (2,12%)
- Cache PNG 512×512 gerado a partir dos DICOMs com normalização por janela dos metadados
- Partição estratificada por paciente: 70/15/15 (treino/validação/teste), 3 sementes (42, 123, 777)

### Modelos Avaliados
| Modelo | Tipo | Pré-treino |
|--------|------|------------|
| ResNet-50 | CNN | ImageNet |
| DINOv2 ViT-B/14 | Vision Transformer | Auto-supervisionado |
| RAD-DINO | Vision Transformer | Radiografias de tórax |

### Treinamento
- Otimizador: AdamW (weight decay 1e-4)
- Loss: Focal Loss (α=0,25, γ=2)
- Agendador: Cosseno
- Parada antecipada: paciência 3 pela AUC de validação
- Oversample de positivos: ×4
- GPU: Tesla T4 (Kaggle)

### Regimes de Ajuste Fino (DINOv2)
- **Sondagem linear:** backbone congelado, apenas cabeça treinada (lr=1e-3)
- **Dois últimos blocos:** cabeça + últimos 2 blocos (lr=5e-5) ← *melhor configuração*
- **Ajuste completo:** todos os parâmetros (lr=1e-5)

### Políticas de Aumento de Dados
- **Baseline:** sem aumento
- **Standard:** recorte aleatório, espelhamento horizontal, rotação ≤10°, variação de brilho/contraste
- **Radiomics:** recorte maior, espelhamentos H+V, rotação ≤20°, brilho/contraste, desfoque gaussiano

---

## Resultados

| Configuração | AUC-ROC |
|---|---|
| *Baseline trivial (TP1)* | 0,50 |
| ResNet-50 (ajuste completo, standard) | 0,656 ± 0,013 |
| DINOv2 (ajuste completo, standard) | 0,671 ± 0,045 |
| RAD-DINO (ajuste completo, standard) | 0,634 ± 0,040 |
| DINOv2 — sondagem linear | 0,603 ± 0,027 |
| **DINOv2 — dois últimos blocos** | **0,707 ± 0,018** |
| DINOv2 — ajuste completo | 0,670 ± 0,037 |
| DINOv2 — sem aumento | 0,693 ± 0,001 |
| DINOv2 — standard | 0,704 ± 0,025 |
| DINOv2 — radiomics | 0,694 ± 0,026 |

**Submissão Kaggle (Versão 5):** Public Score 0.05 / Private Score 0.04

---

## Como Executar

Os notebooks foram desenvolvidos e executados na plataforma **Kaggle** com GPU Tesla T4.

### Datasets necessários (adicionar ao notebook Kaggle)
- `rsna-breast-cancer-detection` — dados oficiais da competição
- `rsna-cache-png-512` — cache de imagens PNG 512×512

> **Importante:** devido ao limite de tempo e memória do Kaggle, cada sessão do Marco-2 foi executada de forma independente. Ao final de cada sessão, os resultados (checkpoints, métricas) devem ser salvos como um novo dataset no Kaggle e adicionados como input na sessão seguinte. Sem esse passo, a próxima sessão não terá acesso aos pesos treinados anteriormente.

### Executando localmente

```bash
# Instalar dependências
pip install torch torchvision transformers timm scikit-learn pydicom opencv-python

# Clonar o repositório
git clone https://github.com/[SEU_USUARIO]/TP2_G6_Screening_Mammography_Breast_Cancer_Detection.git
cd TP2_G6_Screening_Mammography_Breast_Cancer_Detection
```

> **Atenção:** para execução local, ajuste os paths dos datasets nos notebooks conforme sua estrutura de diretórios.

---

## Uso de Inteligência Artificial

Durante o desenvolvimento deste projeto, o **Claude (Anthropic)** foi utilizado como ferramenta de apoio indispensável, especialmente na etapa de debugging e resolução de erros do código.

Entre as principais contribuições:

- **Remapeamento de chaves dos checkpoints:** os pesos salvos durante o treinamento usavam um formato de chave diferente do esperado pelo modelo na inferência (`backbone.model.` → `backbone.`, além de renomeação das projeções de atenção do formato antigo para o novo). O Claude identificou o padrão de incompatibilidade e gerou a função `remap_keys()` que corrigiu os 223 pesos ausentes/inesperados, permitindo o carregamento correto dos 9 checkpoints.

- **Diagnóstico de timeout no Kaggle:** o Claude identificou que o `pip install` sem `--no-index` em ambiente offline do Kaggle tentava acessar o PyPI e causava lentidão extrema, levando ao timeout da Versão 4. A solução foi remover o install e usar os pacotes pré-instalados no ambiente.

- **Correção do pipeline de cache PNG:** o dataset de cache havia sido adicionado sob um usuário diferente do esperado pelo código. O Claude localizou o problema de path e ajustou a busca para verificar múltiplos owners (`dragonx445` e `igorholanda`), além de substituir `any(rglob(...))` por `next(..., None)` para evitar varredura desnecessária de arquivos.

- **Otimização do ensemble:** para a submissão final com 9 modelos, o Claude propôs e implementou o compartilhamento do backbone (`shared_backbone`), evitando o recarregamento do DINOv2 (330MB) 9 vezes, e adicionou TTA com flip horizontal para melhorar as predições.

- **Suporte geral a bugs:** ao longo de todas as sessões de treinamento e submissão, o Claude auxiliou na interpretação de erros, ajuste de hiperparâmetros e estruturação do código de forma mais robusta e legível.

---

## Referências

- Menegola et al. (2017) — Knowledge transfer for melanoma screening
- Chen et al. (2025) — Performance of algorithms in the RSNA 2023 Challenge
- Oquab et al. (2024) — DINOv2
- Dosovitskiy et al. (2021) — Vision Transformer (ViT)
- He et al. (2016) — ResNet
- Pérez-García et al. — RAD-DINO
- Selvaraju et al. (2017) — Grad-CAM
- Sundararajan et al. (2017) — Integrated Gradients
- Adebayo et al. (2018) — Sanity Checks for Saliency Maps
