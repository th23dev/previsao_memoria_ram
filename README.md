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

Para atualizar a base, importe um Excel com a aba `DRAM_2011_2026` ou
`DRAM_2020_2026`, ou um CSV UTF-8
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

Em **Avaliação do modelo**, o painel usa os primeiros 80% dos meses para
treino inicial, arredondando para baixo, e reserva os meses finais para
teste. O modelo prevê um mês por vez e incorpora cada preço observado
somente após prever aquele mês.
Na DDR5, o modelo parte do último preço observado e usa um quarto da mediana
das variações logarítmicas dos últimos 12 preços como tendência para o
primeiro mês. Nos meses seguintes, divide essa tendência pelo número de meses
à frente. Nas outras séries, um modelo autorregressivo estima a relação entre
meses consecutivos com os oito preços anteriores. A previsão combina esse
modelo base com um nível de referência calculado pela média das janelas de
3, 6 e 8 meses. Os pesos favorecem a estimativa com menor erro absoluto em
previsões simuladas dentro do treino. MAE e RMSE são apresentados em US$/GB.

Em **Previsões futuras**, escolha de 1 a 36 meses e clique em **Gerar previsão**.
A projeção começa no mês seguinte ao último registro, novembro de 2026 na planilha
fornecida. O gráfico mostra a estimativa central. A tabela inclui os limites
de uma faixa preditiva nominal de 80%, com a hipótese de erros independentes
e normais na escala logarítmica. A largura da faixa usa a dispersão do modelo
base e é aplicada em torno da previsão combinada. A faixa não inclui a incerteza nos
parâmetros estimados. O CSV inclui a série e os dois limites.


Em **Quando comprar?**, o painel destaca o mês com a menor estimativa central
no horizonte selecionado e compara esse valor com o último preço observado.
O gráfico também marca esse mês. Em caso de empate, o painel indica o primeiro
mês com esse valor.
