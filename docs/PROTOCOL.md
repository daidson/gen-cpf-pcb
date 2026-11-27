# Protocolo experimental

O conjunto de seis execuções investiga se um filtro de pseudorrótulos inspirado
no CPF melhora a adaptação FICS-PCB → PCB DSLR em relação a um limiar fixo.
O desfecho principal é a diferença de AP de IC entre estudantes do mesmo par,
para cada condição de remoção de anotações na FICS. Uma semente permite uma
comparação descritiva. A entrega está prevista para 15/12/2026.

## Desenho aprovado

| Remoção no TRAIN da FICS | Professor Gen0 | Estudantes Gen1 |
|---|---|---|
| 0% | T0 | S0-Fixo e S0-CPF |
| Até 25% | T25 | S25-Fixo e S25-CPF |

- **Fonte.** Usar o split v3. Remover anotações por identidade de anotação no
  recorte de origem, estratificando por classe e aplicando o mesmo sorteio
  às seis versões do recorte. Preservar todas as imagens e manter DEV e TEST
  limpos. Registrar a taxa efetiva e o vínculo de cada rótulo.
- **Alvo.** Dividir por placa física em 99 TRAIN e 66 TEST, com semente 42
  registrada antes da atribuição. Estratificar pelo número de gravações.
  Relatar exposição histórica separadamente. Usar grade de 512 px e manter
  tiles com pelo menos 50% de cobertura pela máscara auxiliar de contorno.
  Registrar tratamento das faixas residuais e cobertura.
- **Modelos.** Usar YOLOv8m em todas as execuções. Cada professor gera um pool
  pós-NMS próprio. Os dois estudantes de cada par partem dos mesmos pesos COCO
  e treinam somente nos tiles DSLR com pseudorrótulos do braço. Todos os tiles
  são mantidos, inclusive os que recebem rótulo vazio. Uma omissão ainda pode
  ensinar fundo. O CPF atua offline e agrega escores sem separar por classe
  dentro de cada grupo de ajuste.
- **Avaliação.** Selecionar checkpoints pelo DEV limpo da FICS com receita
  predefinida. Reportar AP50 e AP50:95 de IC sobre o conjunto de tiles TEST e
  a diferença CPF menos fixo dentro de cada condição. A unidade de entrada
  do avaliador é o tile. Intervalos por placa, se usados, representam
  amostragem de placas. Relatar exposição anterior e os limites de cobertura
  e anotação do TEST. Reservar as caixas IC da DSLR à avaliação.

## Pontos a fechar antes de cada etapa

| Momento | Decisão ou verificação |
|---|---|
| Antes de gerar dados | Registrar sementes de split, ruído e treino separadamente. Fixar regra das bordas e mapeamento de identidades. Criar saídas versionadas e testar o isolamento das partições. |
| Antes de Gen0 | Fixar pesos iniciais, orçamento, épocas, paciência, checkpoint e versões. Confirmar que somente FICS TRAIN entra no ajuste de pesos. |
| Antes da coleta TRAIN | Registrar piso de coleta, NMS e limites de candidatos. Documentar a procedência do controle fixo de 0,25 antes de adotá-lo. |
| Após Gen0, antes de Gen1 | Verificar os pools e congelar grupo, regra de fallback e parâmetros do CPF usando diagnósticos TRAIN sem GT. Uma eventual recoleta gera nova versão do pool antes de qualquer comparação. Cada par usa exatamente o mesmo pool. |
| Antes de avaliar TEST | Fixar decisão de replicação e versão de avaliador, incluindo limites de detecções, regra de truncamento e tratamento de tiles negativos e anotações incompletas. |

A avaliação de truncados tem uma convenção proposta. Usar a fração visível do
GT recortado para definir regiões de borda. Preservar as detecções elegíveis
para GT regular. Aplicar o pré-filtro acordado e rodar COCOeval sobre caixas
regulares com `iscrowd=0`. Validar com casos sintéticos, incluindo sobreposição,
empates, duplicatas, tiles negativos e saturação. Explicitar o pré-filtro ao
relatar AP. A versão candidata da figura fica em revisão local.

O [registro JSON](protocol.json) mantém a configuração de alto nível. O
[plano de execução](EXECUTION.md) define as entregas e verificações.
