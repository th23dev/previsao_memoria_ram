# Previsão de preços de memória RAM

Painel Streamlit para consultar o histórico e prever preços mensais em US$/GB.

## Executar no Windows

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py
```

No Linux ou macOS, use `.venv/bin/python` no lugar de `.\.venv\Scripts\python`.

## Histórico e importação

O painel abre em **Carregar dados**, com o histórico vazio. Selecione a planilha
`memoria_ram_2020_2026_organizado-v2.xlsx` e clique em **Importar arquivo**.
Para remover o histórico e as previsões da sessão, clique em **Limpar dados**
na mesma página.
Na barra lateral, escolha DDR3, DDR4, DDR5 ou o menor preço entre gerações.
As quatro séries Keepa da planilha têm 27 meses consecutivos, de agosto de 2024
a outubro de 2026. Elas representam os menores preços por gigabyte registrados
em cada série. Os registros da McCallum podem ser consultados em **Carregar dados**.

Para atualizar a base, importe um Excel com a aba `DRAM_2020_2026` ou um CSV UTF-8
com as colunas `date`, `series`, `metric`, `value` e `unit`. Use datas ISO
ou DD/MM/AAAA, preços positivos, métrica `usd_per_gb` e unidade `USD/GB`.
Os nomes aceitos em `series` são `DDR3 (Keepa)`, `DDR4 (Keepa)`, `DDR5 (Keepa)`
e `DRAM cheapest (Keepa)`. Cada série precisa ter pelo menos 25 meses consecutivos
e um registro por mês para ser usada na previsão.

## Comparação entre gerações

Em **Comparar gerações**, filtre o período para ver DDR3, DDR4 e DDR5 no mesmo
gráfico. O resumo usa o mês mais recente com registros dentro do período e mostra
a diferença em US$/GB em relação ao menor preço observado naquele mês.

## Avaliação e previsão

Em **Avaliação do modelo**, o painel avalia a regressão linear nos últimos 12 meses
da série selecionada. O modelo usa o logaritmo dos preços dos seis meses anteriores.
MAE e RMSE são apresentados em US$/GB. A avaliação usa preços observados para
prever um mês de cada vez.

Em **Previsões futuras**, escolha de 1 a 36 meses e clique em **Gerar previsão**.
A regressão é treinada com todo o histórico da série. A primeira previsão começa
no mês seguinte ao último registro, novembro de 2026 na planilha fornecida. As projeções
são recursivas e podem acumular erros ao longo do horizonte. A tabela pode ser
baixada em CSV com a identificação da série.


Em **Quando comprar?**, o painel compara o menor preço previsto no horizonte
selecionado com o último registro e mostra a mínima dos últimos 12 meses.
Quando há economia projetada, a seção informa o mês e o preço-alvo em US$/GB.
