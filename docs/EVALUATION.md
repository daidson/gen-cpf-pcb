# Avaliação de IC na DSLR

A coorte contém T0, T25, S0-Fixo, S0-CPF, S25-Fixo e S25-CPF.
O desfecho principal é AP50–95 de IC. Reportar AP50 junto e calcular
CPF − Fixo separadamente para cada condição. Uma semente permite uma
comparação descritiva. A rodada de 08/12/2026 está consolidada em
[Resultados finais](RESULTS.md).

- `gen_cpf_pcb.dslr_eval_gt` inventaria, constrói e verifica as anotações
  de avaliação. Usa ângulos em graus e produz COCO com regiões truncadas
  em tabela separada.
- `gen_cpf_pcb.dslr_test_collect` coleta e verifica as predições sobre os
  tiles TEST, com um registro por tile e sem acesso às anotações. Use
  `verify-set --expect-config docs/test_inference_config.json` junto
  dos argumentos de procedência da coorte e do split. O arquivo fornece
  a mesma receita para todos os modelos e antecede qualquer resultado TEST.
- `gen_cpf_pcb.dslr_eval_metric` calcula o pré-filtro de borda e executa
  COCOeval. Gera uma tabela por coorte e dois contrastes.

O protocolo separa anotação válida sem IC, arquivo vazio, ausência e
erro de formato. As decisões de elegibilidade devem ser registradas antes
de consultar predições e aplicadas a toda a coorte. AP igual a zero exige
GT regular elegível. Na ausência desse GT, o resultado é indefinido.

## Ambiente de referência

O ambiente dos treinos usa Ultralytics 8.4.48 e pycocotools 2.0.11.
O filtro CPF usa scikit-learn 1.7.2 em ambiente próprio, descrito em
`requirements-cpf.txt`. Rode os testes do avaliador no ambiente com
pycocotools, por exemplo a partir da raiz do repositório.

```bash
PYTHONPATH=src /caminho/do/venv/bin/python -B -m pytest tests/test_dslr_eval_gt.py tests/test_dslr_eval_metric.py tests/test_dslr_eval_e2e.py tests/test_dslr_test_collect.py
```

O suporte sintético está em `tests/eval_fixtures.py`. Dados reais, pesos
e manifestos com caminhos locais ficam fora do Git.
