"""Render publication-scale method diagrams and a proposed-design table."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle, FancyArrowPatch


INK='#263238'
SOURCE='#466C91'
TARGET='#8C7040'
CPF='#725887'
GRAY='#66727B'
MM=1/25.4


def page(height_mm):
    fig,ax=plt.subplots(figsize=(178*MM,height_mm*MM),facecolor='white')
    fig.subplots_adjust(left=.025,right=.99,bottom=.025,top=.98)
    ax.set(xlim=(0,180),ylim=(0,104))
    ax.axis('off')
    return fig,ax


def block(ax,x,y,w,h,text,tone=INK,fill='white',fontsize=8):
    ax.add_patch(Rectangle((x,y),w,h,fc=fill,ec=tone,lw=.65,zorder=3))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=fontsize,
            color=INK,linespacing=1.35,zorder=4)


def path(ax,points,tone=INK,dashed=False):
    style=(0,(3,2)) if dashed else '-'
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],lw=.65,color=tone,ls=style,zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                               mutation_scale=6,lw=.65,color=tone,
                               linestyle=style,shrinkA=0,shrinkB=1.5,zorder=2))


def method():
    fig,ax=page(106)
    ax.text(2,101,'(a) Supervisão de origem e inferência no alvo',fontsize=8.5,weight='bold',color=INK)
    ax.text(103,101,'(b) Seleção e adaptação',fontsize=8.5,weight='bold',color=INK)

    block(ax,3,78,23,12,r'$\mathcal{D}_{s}^{\mathrm{tr}}$',SOURCE,'#F4F7FA',10)
    block(ax,35,78,18,12,r'$\mathcal{C}_{\rho}$',SOURCE,'#F4F7FA',10)
    block(ax,65,78,27,12,'Professor YOLO\n'+r'$f_{\theta_{\rho}}$',SOURCE,'#F4F7FA',8.5)
    path(ax,[(26,84),(35,84)],SOURCE)
    path(ax,[(53,84),(65,84)],SOURCE)
    ax.text(58.5,92.5,r'$\widetilde{\mathcal{D}}_{s,\rho}$',ha='center',fontsize=8,color=SOURCE)
    ax.text(3,72,'Origem rotulada',fontsize=7.5,color=SOURCE)
    ax.text(35,72,r'$\rho\leq 0.25$',fontsize=8,color=SOURCE)

    block(ax,3,47,26,13,r'$\mathcal{U}_{t}^{\mathrm{tr}}$',TARGET,'#FAF8F3',10)
    block(ax,65,47,27,13,'Candidatos\n'+r'$\mathcal{P}_{\rho}$',INK,'white',8.5)
    path(ax,[(29,53.5),(65,53.5)],TARGET)
    ax.text(47,56.5,'inferência',ha='center',fontsize=7.2,color=TARGET)
    path(ax,[(78.5,78),(78.5,60)],SOURCE)
    ax.text(3,41,'Alvo sem rótulos',fontsize=7.5,color=TARGET)
    ax.text(65,41,r'$\{(b_i,c_i,s_i)\}_{i=1}^{n}$',fontsize=8,color=INK)

    block(ax,107,66,22,12,'Fixo\n'+r'$\tau_0$',INK,'#F8F8F8')
    block(ax,107,40,22,12,'CPF\n'+r'$\tau_{\mathrm{CPF}}$',CPF,'#F7F3FA')
    block(ax,145,66,27,12,'Estudante\n'+r'$f_{\phi_{\rho}^{F}}$',INK,'white',8.5)
    block(ax,145,40,27,12,'Estudante\n'+r'$f_{\phi_{\rho}^{C}}$',CPF,'#F7F3FA',8.5)
    path(ax,[(92,53.5),(99,53.5),(99,72),(107,72)])
    path(ax,[(99,53.5),(99,46),(107,46)],CPF)
    ax.plot(99,53.5,'o',color=INK,ms=2,zorder=4)
    path(ax,[(129,72),(145,72)])
    path(ax,[(129,46),(145,46)],CPF)
    ax.text(137,76,r'$\widehat{\mathcal{D}}_{t}^{F}$',ha='center',fontsize=8)
    ax.text(137,50,r'$\widehat{\mathcal{D}}_{t}^{C}$',ha='center',fontsize=8,color=CPF)

    ax.plot([2,176],[32,32],color='#A8AFB4',lw=.45)
    ax.text(2,29,'(c) Avaliação em placas distintas',fontsize=8.5,weight='bold',color=INK)
    block(ax,3,7,40,14,r'$\mathcal{D}_{t}^{\mathrm{te}}=(X_t,Y_t)$',TARGET,'#FAF8F3',9)
    block(ax,139,7,33,14,'AP de IC\n'+r'$\mathrm{AP}_{50},\ \mathrm{AP}_{50:95}$',INK,'white',8.5)
    path(ax,[(43,14),(139,14)],TARGET)
    ax.text(88,17.5,'GT restrito à avaliação',ha='center',fontsize=7.5,color=TARGET)
    path(ax,[(158.5,40),(158.5,21)],CPF)
    path(ax,[(172,72),(174,72),(174,25),(166,25),(166,21)])
    path(ax,[(78.5,90),(78.5,95),(177,95),(177,14),(172,14)],SOURCE,True)
    ax.text(127,96.5,'Gen0 (referência)',ha='center',fontsize=7.2,color=SOURCE)
    return fig


def cpf_rule():
    fig,ax=page(60)
    ax.text(3,97,'Regra de seleção inspirada no código CPF',fontsize=8.5,weight='bold',color=INK)
    labels=[(3,72,27,16,r'$\{s_i\}_{i=1}^{n}$'),
            (44,72,35,16,'GMM\n2 componentes'),
            (95,72,35,16,r'$\hat z_i,\ \log\hat p(s_i)$'),
            (144,72,31,16,r'$\tau=s_{i^*}$')]
    for x,y,w,h,t in labels:block(ax,x,y,w,h,t,CPF if x>90 else INK,'white',8.5)
    for a,b in [(30,44),(79,95),(130,144)]:path(ax,[(a,80),(b,80)])
    ax.text(3,48,r'$\hat p(s)=\hat w_0\mathcal{N}(s;\hat\mu_0,\hat\sigma_0^2)+\hat w_1\mathcal{N}(s;\hat\mu_1,\hat\sigma_1^2)$',fontsize=9,color=INK)
    ax.text(3,25,r'$i^*=\arg\max_{i:\hat z_i=1}\ \hat p(s_i)$',fontsize=10,color=CPF)
    ax.text(102,25,r'$\mathcal{A}=\{i:s_i>\tau\}$',fontsize=10,color=CPF)
    ax.text(3,4,'Sem ajuste válido: regra de fallback a definir no protocolo.',fontsize=7.5,color=GRAY)
    return fig


def design_table():
    fig,ax=page(67)
    cols=[3,30,64,121,177]
    ax.text(3,98,'Matriz mínima proposta (uma arquitetura, uma semente)',fontsize=8.5,weight='bold',color=INK)
    ax.plot([3,177],[90,90],color='black',lw=.8)
    headers=['Execução',r'Ruído $\rho$','Seleção no alvo','Modelo']
    for x,t in zip(cols,headers):ax.text(x,83,t,fontsize=8,weight='bold')
    ax.plot([3,177],[78,78],color='black',lw=.45)
    rows=[['T0','0%','—','Gen0'],['S0-F','0%','Fixo','Gen1'],['S0-C','0%','CPF','Gen1'],
          ['T25','25%','—','Gen0'],['S25-F','25%','Fixo','Gen1'],['S25-C','25%','CPF','Gen1']]
    for i,row in enumerate(rows):
        y=68-i*10
        for x,t in zip(cols,row):ax.text(x,y,t,fontsize=8)
        if i==2:ax.plot([3,177],[45,45],color='#A0A0A0',lw=.35)
    ax.plot([3,177],[11,11],color='black',lw=.8)
    ax.text(3,2,'T: professor; S: estudante. Sem resultados medidos. Receita de ruído ainda não definida.',fontsize=7.2,color=GRAY)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'svg.fonttype':'none','pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
    figs=[('method',method()),('cpf_rule',cpf_rule()),('design_table',design_table())]
    with PdfPages(args.output/'architecture_A2.pdf') as pdf:
        for name,fig in figs:
            for ext in ['pdf','svg','png']:fig.savefig(args.output/f'{name}.{ext}',dpi=300,facecolor='white')
            pdf.savefig(fig,facecolor='white')
            plt.close(fig)
    captions={
      'method':'Figura 1. Esquema metodológico proposto. (a) O operador de corrupção Cρ atua exclusivamente no TRAIN rotulado de origem; o professor produz candidatos no TRAIN não rotulado do alvo. (b) Os mesmos candidatos são selecionados por limiar fixo ou CPF para treinar estudantes separados. (c) Gen0 e ambos os Gen1 são avaliados com GT de IC em placas distintas; não há retorno do TEST ao treinamento. A linha tracejada indica a avaliação do Gen0. Arquitetura/tamanho YOLO, receita de corrupção, inicialização, eventual suporte de origem e políticas de seleção permanecem em definição e não são detalhados no diagrama. A comparação é repetida por condição de ruído; o pool não é compartilhado entre professores diferentes.',
      'cpf_rule':'Figura 2. Operador high conforme a estrutura do código PWOOD: ajustar uma mistura de duas gaussianas, obter a atribuição de componente e selecionar o score do ponto atribuído ao componente 1 com maior densidade da mistura. O chamador oficial mantém scores estritamente maiores que o limiar. Não é um corte de posterior 0,5. A aplicação GEN é uma adaptação sobre candidatos pós-processados; escopo, proteções e fallback permanecem abertos. Não há dados ou distribuições experimentais representados.',
      'design_table':'Tabela 1. Matriz mínima em discussão: dois níveis de corrupção total na origem (0% e 25%), dois filtros por professor e uma geração de estudante, totalizando seis treinamentos. T0/T25 também fornecem a referência source-only. Uma arquitetura e uma semente são propostas para limitar custo. Nenhuma linha contém resultados; esta matriz não foi executada nem congelada.'}
    (args.output/'captions.json').write_text(json.dumps(captions,indent=2,ensure_ascii=False)+'\n')
    print(f'Figuras acadêmicas renderizadas em {args.output}')


if __name__=='__main__':main()
