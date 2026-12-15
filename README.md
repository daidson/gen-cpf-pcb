# GEN + CPF em placas de circuito impresso

Trabalho de Visão Computacional apresentado em 15/12/2026. O experimento
comparou um filtro de pseudorrótulos inspirado no CPF do PWOOD com um limiar
fixo de 0,25 na adaptação do GEN da FICS-PCB para a PCB DSLR.

O experimento usou YOLOv8m, dois professores e quatro estudantes. Dentro de
cada par, os estudantes partiram dos mesmos pesos COCO e receberam
pseudorrótulos selecionados do mesmo conjunto de detecções do professor. Na
DSLR TEST, o CPF elevou a AP50–95 de circuitos integrados em **1,31 ponto
percentual** sem remoção de anotações e em **0,69 ponto percentual** com
24,93% de remoção no treino FICS. A avaliação foi feita em tiles de
512 × 512 pixels de placas reservadas.

- [Resultados finais, cobertura e limites](docs/RESULTS.md)
- [Protocolo experimental](docs/PROTOCOL.md)
- [Plano de execução e critérios de aceite](docs/EXECUTION.md)
- [Configuração de alto nível](docs/protocol.json)
- [Figuras e notação](architecture/README.md)
- [Padrão visual](VISUAL_STANDARDS.md)
- [Origem GEN e condições de integração](UPSTREAM.md)
- [Avaliador e verificação da inferência](docs/EVALUATION.md)
- [Slides introdutórios e demonstração offline versionados](presentation/README.md)

A apresentação usada na disciplina e a demo com fotos reais ficam em
`outputs/presentation_v2/` no ambiente local. Dados, pesos, ambientes e
execuções também ficam no ambiente local.
