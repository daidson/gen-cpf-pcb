# Apresentação e demonstração GEN + CPF

Abra `gen_cpf_pcb.pptx` no PowerPoint. São seis slides editáveis com notas.
A sequência inclui pergunta, split por placa, comparação pareada, filtros,
avaliação e referências. O estado do TEST aparece como pendente.

Abra `demo.html` em um navegador. É um arquivo autônomo que funciona
offline. A placa é um esquema original, e os escores são sintéticos.
As caixas aceitas são calculadas pelo mesmo código usado no experimento
quando o HTML é gerado.

## Roteiro da demo

1. Mostre o grupo de 12 candidatos. O fixo aceita 11 caixas com escore
   ≥ 0,25. O CPF aceita 6 acima do limiar estimado de 0,66.
2. Aponte o escore 0,66, rejeitado pela comparação estrita do CPF.
3. Troque para três candidatos. O CPF usa fallback 0,02 e rejeita o escore
   exatamente igual a 0,02. A passagem entre os cenários ilustra o
   comportamento da política. A qualidade será medida por AP no TEST.

O slide “O mesmo pool, dois filtros” contém o exemplo de 12 candidatos
para uso caso o navegador não esteja disponível.

## Regenerar

Da raiz do repositório, use o ambiente com `requirements-cpf.txt`
para o HTML. Para o PPTX, use um ambiente com Pillow, numpy e
python-pptx 1.0.2.

```bash
PYTHONPATH=src python -B presentation/build_demo.py
PYTHONPATH=src python -B presentation/build_slides.py
```
