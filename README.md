# GEN + CPF em placas de circuito impresso

Projeto de Visão Computacional, com entrega em 15/12/2026. Investiga se
filtragem de pseudorrótulos inspirada no CPF do PWOOD melhora a adaptação
do GEN da FICS-PCB para a PCB DSLR.

O desenho usa YOLOv8m, dois professores e quatro estudantes. Os professores
recebem a FICS TRAIN com 0% e até 25% de remoção de anotações. Os pares de
estudantes partem dos mesmos pesos COCO e usam tiles DSLR e pseudorrótulos
produzidos a partir do mesmo pool por professor. A avaliação de IC usa placas
DSLR reservadas. Os seis treinos terminaram e os checkpoints foram
verificados. O avaliador passou em testes com dados sintéticos. A avaliação
na DSLR TEST está pendente.

- [Protocolo experimental](docs/PROTOCOL.md)
- [Plano de execução e critérios de aceite](docs/EXECUTION.md)
- [Configuração de alto nível](docs/protocol.json)
- [Figuras e notação](architecture/README.md)
- [Padrão visual](VISUAL_STANDARDS.md)
- [Origem GEN e condições de integração](UPSTREAM.md)
- [Avaliador e verificação da inferência](docs/EVALUATION.md)
- [Apresentação e demonstração offline](presentation/README.md)

Código, testes, configurações, documentação científica e figuras podem ser
versionados. Dados, pesos, ambientes e execuções permanecem externos.
