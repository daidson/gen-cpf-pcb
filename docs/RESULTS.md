# Resultados finais na PCB DSLR

A avaliação foi concluída em 08/12/2026. As métricas abaixo medem circuitos
integrados (IC) nos tiles elegíveis da DSLR TEST. Os seis modelos são
YOLOv8m. Em cada condição, os braços Fixo e CPF partiram do mesmo pool de
detecções do professor no DSLR TRAIN e da mesma receita de treinamento.
O Fixo usou o corte de 0,25. O CPF adaptado estimou um limiar por gravação
com os escores de todas as classes em conjunto. Veja o
[protocolo](PROTOCOL.md) e a [implementação da avaliação](EVALUATION.md).

## Desempenho dos modelos

| Modelo | Remoção de anotações na FICS TRAIN | AP50 (%) | AP50–95 (%) |
|---|---:|---:|---:|
| T0 | 0% | 32,65 | 12,01 |
| T25 | 24,93% | 24,22 | 7,91 |
| S0-Fixo | 0% | 38,90 | 13,18 |
| S0-CPF | 0% | 39,84 | 14,49 |
| S25-Fixo | 24,93% | 32,95 | 11,03 |
| S25-CPF | 24,93% | 35,14 | 11,72 |

| Remoção na FICS TRAIN | CPF − Fixo em AP50 (p.p.) | CPF − Fixo em AP50–95 (p.p.) |
|---|---:|---:|
| 0% | +0,93 | +1,31 |
| 24,93% | +2,19 | +0,69 |

As diferenças foram calculadas antes do arredondamento. O CPF teve AP50–95
maior nos dois pares de estudantes. Os quatro estudantes também superaram
os respectivos professores na métrica principal. Os contrastes são
descritivos para a coorte avaliada.

## Cobertura e tratamento de bordas

- A métrica abrange 3.167 tiles elegíveis de 278 gravações e 61 placas. A
  coleta processou 3.224 tiles. Foram excluídos 57 tiles de gravações com
  anotação vazia sem confirmação de ausência de IC.
- A grade usa tiles de 512 × 512 pixels com passo de 512. A máscara da
  placa decide quais tiles entram. Uma fração visível de pelo menos 50% da
  caixa de referência gera um fragmento regular. Uma fração positiva
  inferior a 50% gera uma região truncada para o pré-filtro. A avaliação
  usa COCOeval por tile e a mesma receita de inferência para toda a coorte.
- Das 3.874 instâncias de IC nas gravações elegíveis, 3.468 geraram pelo
  menos um fragmento regular, 252 geraram apenas regiões truncadas e 154
  ficaram fora dos tiles aceitos. O desempenho medido depende da cobertura
  da grade e da convenção de borda.

## Continuidade da pesquisa

A próxima hipótese é testar se a concordância entre recortes sobrepostos
melhora a seleção de pseudorrótulos e a detecção de IC próximos às bordas.
Uma comparação com os pesos atuais pode medir primeiro o efeito da
sobreposição e da consolidação de caixas na foto inteira. Com a geometria
de recortes fixa, outra comparação pode avaliar o efeito da regra de
seleção de pseudorrótulos. Os resultados acima são a referência do
experimento por tile para essa pesquisa.
