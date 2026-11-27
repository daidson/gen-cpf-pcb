# Plano de execução

Cada etapa entrega arquivos ou configurações reproduzíveis e uma checagem
antes da seguinte. Os caminhos de dados e artefatos são fornecidos pelo
ambiente local. O [protocolo](PROTOCOL.md) fornece as decisões científicas.

| Ordem | Entrega | Evidência de aceite |
|---|---|---|
| 1. Preparar FICS | Construtor de remoção, validação de identidades e manifestos 0% / até 25%. | Grupos de seis conferidos, mesmos conjuntos de imagens, taxa efetiva por classe, hashes de DEV/TEST intactos e teste de associação à variante correta. |
| 2. Preparar DSLR | Inventário de placa/gravação, split e gerador de tiles independentes de GT. Pode avançar junto da etapa 1. | Manifestos disjuntos e cobertura declarada. Raiz TRAIN sem rótulos de IC. Parser em graus e rótulos corrigidos em raiz exclusiva de avaliação. |
| 3. Validar interfaces | Coletor, filtros, merge e avaliador com testes em CPU. | Executar um fluxo sintético de ponta a ponta. Conferir candidatos, rótulos, vazios, diferença por política, retomada por manifesto e métrica de IC. Incluir escore exatamente no limiar fixo, dois truncados, duplicata e proteção de GT regular. |
| 4. Treinar professores | T0 e T25, mesma receita, DEV FICS limpo. A preparação da DSLR pode continuar durante os treinos. | Checkpoints, logs e hashes da entrada. Registrar melhor época e teto de treino. |
| 5. Congelar política | Coletar um pool pós-NMS por professor apenas no DSLR TRAIN. | Registrar distribuição de escores, saturação, tamanhos de grupos, fallback e tiles vazios. Documentar regra e hashes antes dos estudantes. |
| 6. Treinar estudantes | S0-Fixo/S0-CPF e S25-Fixo/S25-CPF. | Por condição, mesmo pool, tiles, pesos COCO e receita. Manifestos e scores em arquivo lateral, com rótulos YOLO de cinco colunas. |
| 7. Avaliar e relatar | Decidir replicação antes de consultar resultados TEST. Avaliar seis checkpoints e produzir tabela, gráficos e análise de erros. | AP50 e AP50:95 de IC, contraste CPF menos fixo por condição, recortes qualitativos pareados, limitações e versões usadas. |

## Contratos entre etapas

- **Preparação → treino.** Manifestos com IDs de placa, gravação, tile e
  arquivo. Registrar semente, regra de seleção e hashes para detectar troca
  de dataset ou cache incompatível.
- **Coleta → filtros.** Cada inferência tem um manifesto de tiles, incluindo
  tiles sem detecções. Cada candidato tem ID estável, classe, caixa e score.
  Registrar checkpoint, versão do software, NMS, piso e limite.
- **Filtros → Gen1.** Cada braço entrega labels e IDs aceitos. Conferir por
  tile a contagem de candidatos, aceitos e vazios. Cada retomada valida o
  manifesto de conclusão e sua procedência.
- **Inferência TEST → avaliação.** Usar predições e GT com IDs consistentes
  e limites declarados. AP zero é resultado válido. Aplicar a mesma
  convenção de borda aos seis modelos.

Os módulos independentes de preparação e os testes sintéticos podem começar
de imediato. A incorporação de módulos do GEN depende da confirmação de
permissões e da proveniência descrita em [UPSTREAM.md](../UPSTREAM.md).
