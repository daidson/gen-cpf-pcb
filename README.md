# GEN + CPF em placas de circuito impresso

Projeto da disciplina de Visão Computacional, com entrega em 15/12/2026.
Estuda filtragem de pseudorrótulos inspirada no CPF do PWOOD, adaptada ao GEN,
na transferência FICS-PCB → PCB DSLR. Ainda não há resultados experimentais novos.

## Desenho experimental

FICS fornece supervisão de origem. Corrupção artificial total de até 25% é
restrita ao TRAIN; DEV/TEST permanecem limpos. Imagens DSLR TRAIN são usadas
sem caixas de IC no treino; outras placas físicas são reservadas à avaliação.
O split precede tiles e aumentações. TEST não orienta escolhas.

Proposta em revisão: YOLOv8m, remoção de anotações em 0/25%, dois professores,
quatro estudantes fixo/CPF, uma geração e uma semente. A comparação é exploratória.
Inicialização, receita de dados/treino e parâmetros CPF ainda serão congelados.

Decisões aprovadas: mesmos tiles por par, inclusive arquivos vazios quando
nenhuma caixa é aceita; scikit-learn versionado com paridade a verificar;
max_det opcional; origem GEN rastreável. Rótulo vazio ensina fundo, inclusive
para objetos omitidos. Nenhuma execução nova foi iniciada.

## Materiais

- [Protocolo científico](docs/protocol.json)
- [Figuras e notação](architecture/README.md)
- [Padrão visual](VISUAL_STANDARDS.md)
- [Origem GEN e condições de integração](UPSTREAM.md)

Código, testes, configurações, documentação científica e figuras são versionados.
Dados, pesos, ambientes e execuções volumosas permanecem externos.
Nenhum módulo GEN foi importado nesta etapa. Treinos longos são executados
pelo responsável pelo projeto, após congelamento da receita e verificações.
