# Classificação de Grãos de Trigo – Seeds Dataset (CRISP-DM)

Este repositório implementa, em Python, um fluxo completo de **aprendizado de máquina para classificação de variedades de trigo** (Kama, Rosa e Canadian) utilizando o **Seeds Dataset** do UCI Machine Learning Repository, seguindo a metodologia **CRISP-DM**.

O código principal está no notebook:

`notebooks/seeds_classificacao_trigo_crispdm.ipynb`

---

## 1. Visão geral do projeto

Em cooperativas agrícolas de pequeno porte, a classificação dos grãos de trigo é frequentemente feita de forma **manual**, por especialistas, a partir de medições físicas em laboratório. Esse processo:

- consome tempo;
- é sujeito a erros humanos;
- dificulta padronização entre diferentes operadores.

O objetivo deste projeto é **demonstrar a viabilidade de automatizar essa classificação** usando modelos de aprendizado de máquina, a partir das mesmas medições físicas utilizadas no laboratório.

---

## 2. Objetivos

1. Aplicar a metodologia **CRISP-DM** ao problema de classificação de grãos de trigo.  
2. **Explorar e pré-processar** o Seeds Dataset.  
3. Implementar e comparar diferentes algoritmos de classificação.  
4. **Otimizar hiperparâmetros** com GridSearchCV.  
5. Interpretar os resultados e extrair **insights relevantes** para o contexto de uma cooperativa agrícola.

---

## 3. Tecnologias utilizadas

- **Linguagem**: Python 3.x  
- **Bibliotecas principais**:
  - `pandas`, `numpy` – manipulação de dados
  - `matplotlib`, `seaborn` – visualização
  - `scikit-learn` – pré-processamento, modelos de ML, GridSearchCV
- **Ambiente de desenvolvimento**:
  - Jupyter Notebook / VS Code (Jupyter extension)

---

## 4. Estrutura do projeto

    ```bash
    FASE4-CAP3/
    └── seeds_classificacao/
        ├── data/
        │   └── seeds.csv              # Dataset Seeds (UCI) em formato texto/CSV
        ├── notebooks/
        │   └── seeds_classificacao_trigo_crispdm.ipynb
        └── README.md  
    ```

Observação: as pastas models/ e reports/ foram criadas para uma organização mais profissional do projeto, permitindo no futuro salvar modelos treinados e relatórios exportados, respectivamente.

---

## 5. Como executar o projeto (passo a passo)
Abaixo, um guia detalhado pensado para alguém que nunca rodou esse tipo de projeto em Python.

- Pré-requisitos:
    Python 3.x instalado
    Pip funcionando no terminal (pip --version)
    VS Code ou Jupyter Notebook (opcional mas recomendado)

- Clonar ou baixar o projeto
    Se estiver usando Git:
        git clone https://github.com/GiovanaAgudo/curso1TIAOS-Fase4-CTWP-cap3
        cd FASE4-CAP3/seeds_classificacao

    Ou, se baixou um .zip pelo FIAP/Teams:
        Extraia o .zip em uma pasta de sua preferência.
        Navegue até a pasta FASE4-CAP3/seeds_classificacao.

- Instalar dependências
    No terminal:
        pip install pandas numpy matplotlib seaborn scikit-learn jupyter

- Abrir o notebook:
    Há duas opções:

    Opção A – Usando VS Code:
        Abra o VS Code na pasta seeds_classificacao.
        Clique em notebooks/seeds_classificacao_trigo_crispdm.ipynb.
        Selecione o kernel Python correto (o da sua venv, se estiver usando).
        Execute as células na ordem.

    Opção B – Usando Jupyter:
        No terminal:
        jupyter notebook
        Depois:
        Navegue até notebooks/.
        Abra seeds_classificacao_trigo_crispdm.ipynb.
        Execute as células em sequência, de cima para baixo.

---

6. Descrição do dataset (Seeds Dataset – UCI)

O Seeds Dataset contém 210 amostras de grãos de trigo, pertencentes a 3 variedades:
    - Kama
    - Rosa
    - Canadian
    - Cada amostra possui 7 atributos numéricos:
    - area – área do grão
    - perimeter – perímetro do contorno
    - compactness
    - length_of_kernel – comprimento do núcleo
    - width_of_kernel – largura do núcleo
    - asymmetry_coefficient – coeficiente de assimetria
    - length_of_kernel_groove – comprimento do sulco do núcleo
    - Mais a coluna class, com os rótulos numéricos (1, 2, 3) mapeados para as três variedades.

---

7. Metodologia CRISP-DM aplicada

O notebook segue as etapas clássicas da metodologia CRISP-DM:

- Entendimento do Negócio
    Problema: classificação manual de variedades de trigo em cooperativas é lenta e sujeita a erros.
    Objetivo: usar ML para automatizar parte desse processo, aumentando rapidez e padronização.
    Benefícios esperados:
    Redução do tempo de triagem;
    Menos variabilidade entre operadores;
    Base histórica para análises futuras de qualidade.

- Entendimento dos Dados
    No notebook, são realizadas as seguintes análises:
    df.info() → tipos das colunas e verificação de valores ausentes.
    df.describe() → estatísticas descritivas (média, desvio padrão, quartis).
    Histogramas das features → entendimento da forma da distribuição.
    Boxplots → identificação de outliers e dispersão por variável.
    Scatter plots e pairplot → análise de separabilidade entre classes.
    Conclusão: as medidas físicas são bem comportadas e oferecem boa separabilidade entre Kama, Rosa e Canadian.

- Preparação dos Dados
    Principais passos:
    Separação de features (X) e target (y):
    X = todas as colunas numéricas exceto class
    y = coluna class

    Split treino/teste:
    70% treino / 30% teste
    stratify=y para preservar a proporção das classes

    Escalonamento:
    Uso de StandardScaler
    Fit apenas em X_train
    Transform em X_train e X_test

    Essa etapa é fundamental para modelos que dependem de distância (KNN) ou hiperplanos (SVM).

- Modelagem
    São treinados três algoritmos de classificação:
        K-Nearest Neighbors (KNN)
        Support Vector Machine (SVM, kernel linear)
        Random Forest

    Estratégia:
        Criar um dicionário de modelos (models)
        Treinar todos em loop sobre X_train_scaled, y_train
        Avaliar depois em X_test_scaled

- Avaliação dos modelos
    Para cada modelo, são calculadas:
        Acurácia
        Precisão (Precision, macro)
        Recall (macro)
        F1-score (macro)
        Matriz de confusão
        Uma tabela consolidada é criada com os resultados, permitindo comparar diretamente o desempenho dos algoritmos.

    Resultado geral:
        RandomForest teve o melhor desempenho baseline.
        KNN e SVM ficaram muito próximos entre si.

- Otimização de hiperparâmetros (GridSearchCV)
    Dois modelos são selecionados para otimização:
        RandomForest
        KNN

São definidos grids de hiperparâmetros:
    RandomForest:
        n_estimators: [50, 100, 200]
        max_depth: [None, 5, 10, 20]
        min_samples_split: [2, 5, 10]

    KNN:
        n_neighbors: [3, 5, 7, 9]
        weights: ["uniform", "distance"]
        metric: ["euclidean", "manhattan"]

    Com GridSearchCV:
        cv=5 (validação cruzada)
        scoring="f1_macro"
        n_jobs=-1 (uso de todos os núcleos da CPU)

Os melhores estimadores (best_estimator_) são resgatados e avaliados novamente no conjunto de teste.

Insight importante:
    No cross-validation, o KNN otimizado atinge F1-macro muito alto (~0.94).
    No conjunto de teste, KNN otimizado e RandomForest otimizado apresentam desempenho similar (~0.89), mostrando que o modelo é robusto e generaliza bem.

- Interpretação dos resultados
    Os três modelos apresentam bom desempenho → o problema é altamente adequado a ML.
    RandomForest é um excelente baseline, mas KNN, após tuning, mostra desempenho competitivo e custo computacional baixo.
    As matrizes de confusão evidenciam que a maior parte dos erros ocorre em regiões de fronteira entre classes, o que é esperado em problemas reais.

---

8. Decisões técnicas:

- StandardScaler
    Escolhido para padronizar todas as features (média 0, desvio 1).
    Essencial para:
    KNN – usa distâncias no espaço de atributos
    SVM – sensível à escala dos dados

    RandomForest não exige escalonamento, mas pode utilizá-lo sem prejuízo.

- Métrica principal: F1-macro
    calcula F1 por classe,
    faz a média simples,
    valoriza desempenho consistente em todas as classes.
    Por isso, tanto na comparação quanto no GridSearchCV, F1-macro foi usado como métrica central.

- KNN, SVM e RandomForest
    KNN:
        simples,
        interpretável,
        serve como baseline forte em dados tabulares e bem separados.

    SVM (linear):
        eficiente em datasets com boa separação linear,
        robusto contra overfitting em amostras pequenas.

    RandomForest:
        poderoso para dados tabulares,
        lida bem com interações não lineares,
        fornece ótima performance baseline.
        A combinação dos três oferece uma visão ampla do espaço de soluções.

- Validação cruzada com cv=5
    - Balanceia bem custo computacional e robustez estatística.
    - Gera uma estimativa mais estável do desempenho médio do modelo do que um único split treino/teste.

---

9. Resultados (resumo):
    Os modelos baseline já apresentam alta acurácia e F1-macro.

    O processo de tuning:
    melhora a robustez dos modelos,
    mostra que KNN otimizado é uma excelente opção final,
    evidencia que as características físicas medidas são suficientes para automatizar a classificação das três variedades de trigo.

    Na prática, o modelo pode ser usado como:
    Filtro automático inicial de amostras em laboratório;
    Apoio ao especialista humano, que revisa apenas casos mais ambíguos;
    Ferramenta para gerar histórico de classificações, ajudando na gestão da qualidade.


10. Conclusão:
Este projeto demonstra, na prática, como aplicar o ciclo CRISP-DM a um problema realista de classificação de grãos de trigo, passando por:
    - entendimento de negócio,
    - análise e preparação dos dados,
    - construção de modelos,
    - avaliação e otimização,
    - interpretação dos resultados no contexto agrícola.