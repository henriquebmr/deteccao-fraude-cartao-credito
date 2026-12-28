# Detecção de Fraudes em Cartões de Crédito com Machine Learning

Projeto desenvolvido para o desafio do bootcamp **Dados com Python e IA** da **DIO** em parceria com o **Santander**. O objetivo é construir um pipeline completo de Machine Learning em Python para detectar transações fraudulentas em um cenário de forte desbalanceamento de classes, priorizando métricas adequadas e explicabilidade do modelo.

---

## 📌 O Problema e o Desbalanceamento

Em problemas reais de detecção de fraude, a classe positiva (fraude) é extremamente rara. Na base de dados utilizada:
- **Total de transações:** 284.807
- **Transações normais (`Class = 0`):** ~99,83%
- **Transações fraudulentas (`Class = 1`):** ~0,17% (492 casos)

### Por que a acurácia engana?
Um modelo ingênuo que simplesmente classifica **todas** as transações como "não fraude" teria mais de **99,8% de acurácia**, mas seria completamente inútil para o negócio, pois não impediria nenhuma fraude.

Por isso, o foco da avaliação neste projeto saiu da acurácia e foi direcionado para a **classe de fraude (1)**:
- **Recall (Revocação):** mede quantas fraudes reais o modelo conseguiu capturar (métrica principal para evitar prejuízo financeiro).
- **Precision (Precisão):** mede quantas das transações marcadas como fraude eram realmente fraude (importante para reduzir falsos alarmes e atrito com o cliente).
- **F1-Score:** média harmônica que equilibra Precision e Recall.
- **PR-AUC (Curva Precisão-Recall):** mais informativa que a curva ROC em bases altamente desbalanceadas.

---

## 📊 Base de Dados

Os dados são carregados diretamente via URL no notebook com `pandas.read_csv`, sem necessidade de armazenar o arquivo `.csv` no repositório (respeitando o limite de 100 MB do GitHub):
- **Fonte:** `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
- **Variáveis:** `Time` (tempo decorrido), `Amount` (valor da transação), `Class` (alvo: 0 ou 1) e `V1` a `V28` (componentes anonimizados via PCA para proteção de privacidade).

---

## ⚙️ Etapas do Projeto

1. **Exploração dos Dados (EDA):** carregamento via URL, verificação de valores nulos (nenhum encontrado), tipos de dados e visualização do desbalanceamento e da distribuição assimétrica da coluna `Amount`.
2. **Preparação dos Dados:**
   - Transformação logarítmica no valor da transação (`np.log1p(Amount)`) criando a coluna `Amount_log`.
   - Divisão estratificada em treino (80%) e teste (20%) com `stratify=y` para manter a proporção exata de 0,17% de fraudes em ambos os conjuntos.
   - Padronização das colunas `Time` e `Amount_log` com `StandardScaler` ajustado **apenas no treino** (evitando *data leakage*).
3. **Treinamento e Comparação de Modelos:**
   - **Regressão Logística** (*baseline*).
   - **Random Forest** (com `class_weight="balanced"`).
   - **XGBoost** (com `scale_pos_weight` proporcional à razão entre classes).
4. **Avaliação:** análise do `classification_report`, Matrizes de Confusão, Curva ROC e Curva Precisão-Recall.
5. **Ajuste e Otimização:**
   - Construção de um `Pipeline` unindo `ColumnTransformer` (`StandardScaler`) e o modelo `XGBClassifier`.
   - Redução do limiar de decisão (*threshold*) de **0.5 para 0.3** para aumentar a sensibilidade (Recall) na detecção de fraudes.
   - Otimização de hiperparâmetros com `GridSearchCV` e validação cruzada estratificada (`StratifiedKFold`, 3 folds) focado em `scoring="recall"`.
6. **Explicabilidade (XAI):**
   - Análise da importância das variáveis (*Feature Importance*) nativa do XGBoost.
   - Aplicação do **SHAP** (*Summary Plot* e *Waterfall Plot*) para explicar tanto o comportamento global do modelo quanto decisões individuais em casos reais de fraude.

---

## 📈 Comparação dos Modelos (Classe Fraude)

| Modelo | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística | [0.XX] | [0.XX] | [0.XX] | [0.XX] |
| Random Forest | [0.XX] | [0.XX] | [0.XX] | [0.XX] |
|
