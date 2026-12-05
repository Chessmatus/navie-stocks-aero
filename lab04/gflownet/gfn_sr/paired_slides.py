"""Generate the Beamer deck using the preamble used for the fourth lab."""
import json
import shutil
import subprocess
from pathlib import Path

from ..protocol import ROOT
from ..terminal_gallery import dot_program
from .measurements import load
from .distributions import samples, common_boundaries, distribution_figure
from .fit import evaluate
from .paired_report import OUT

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TARGETS = [r'f=ax^2',r'f=ax^2+by',r'f=a(x-y)^2+b\log(1+y)',
           r'f=a(x+y)/(1+x^2)',r'f=xy',r'f=a(x-y)^2',
           r'\ddot q=kq+d\dot q',r'\ddot q=k\sin q+d\dot q',
           r'w_z=-(u_x+v_y)',r'\alpha=a\sqrt U+bU',r'\beta=a\sqrt U+bU']
OUTPUTS = ['f']*6+[r'\ddot q',r'\ddot q',r'w_z',r'\alpha',r'\beta']

def residual_figure(items):
    fig,axes=plt.subplots(1,2,figsize=(7.8,2.75),layout='constrained')
    for j,(ax,idx) in enumerate(zip(axes,[1,2])):
        case=load(idx)
        splits,_,ys=case['compact'];x,y=splits['test'];u=x[:,0];y=y*ys
        ax.axhline(0,color='#888888',lw=.6)
        for r,label,color in zip(items[18+2*j:20+2*j],('RMSE','J'),('#225786','#ae302a')):
            t=r['winner'];pred=evaluate(t['prefix'],x,r['variables'],t['constants'])*ys
            ax.plot(10*u,pred-y,label=label,color=color,lw=1.4)
        a,b=case['new_reference']['weights']
        ax.plot(10*u,a*np.sqrt(u)+b*u-y,label='Эталон',color='#444444',ls=':',lw=1.5)
        ax.set_xlabel('Частота, ГГц')
        ax.set_ylabel('Прогноз − измерение, '+('Нп/м' if j==0 else 'рад/м'))
        ax.set_title('Затухание' if j==0 else 'Фазовый коэффициент')
        ax.grid(alpha=.15);ax.legend(fontsize=8)
    fig.savefig(OUT/'microwave_residuals.pdf');plt.close(fig)

def num(v):
    return f'{v:.4g}'

def results_table(title,pairs):
    body='\n'.join(f"{a['title']} & {num(a['winner']['test_mse'])} & {num(b['winner']['test_mse'])} & {num(a['reference']['test_mse'])} "+r'\\' for a,b in pairs)
    return (r'\begin{frame}{'+title+r'}\small'+'\n'+r'''
Победитель каждого запуска выбран по validation среди 1024 финальных деревьев.
В таблице приведена MSE на отложенной выборке в квадрате единиц отклика.
\medskip
\begin{center}\footnotesize
\begin{tabular}{@{}lrrr@{}}\toprule
Задача & Награда RMSE & Награда $J$ & Эталон\\\midrule
'''+body+r'''
\bottomrule\end{tabular}\end{center}
Сопоставляем значения внутри строки. У физических откликов разные единицы и масштабы.
\end{frame}
''')

def appendix(r,i,histogram,medians):
    xs=r['input_scales'];n=r['name']
    if n in ('phase','attenuation'):scale=r'$U=f/(10\,\text{ГГц})$.'
    elif n=='wake':scale=fr'$A=u_x/{xs[0]:.6g}$, $B=v_y/{xs[1]:.6g}$.'
    elif r['variables']==['Q','V']:scale=fr'$Q=q/{xs[0]:.6g}$, $V=\dot q/{xs[1]:.6g}$.'
    else:scale='$x,y$ в единицах исходной выборки.'
    w=r['winner'];latex=r['latex']
    return (r'\begin{frame}{'+r['title']+'~--- награда '+r['reward'].upper()+r'}\footnotesize'+'\n'
            +'Эталон $'+TARGETS[i]+'$. '+scale+'\n'+
            r'\begin{columns}[c,onlytextwidth]\begin{column}{.49\linewidth}\centering'
            +r'\includegraphics[width=\linewidth,height=.41\textheight,keepaspectratio]{'
            +r['tree'].replace('.svg','.pdf')+r'}\end{column}'
            +r'\begin{column}{.50\linewidth}\centering\scriptsize Распределение MSE'
            +r'\par\includegraphics[width=\linewidth]{'+histogram+r'}\end{column}\end{columns}\smallskip'+'\n'
            +r'После подбора коэффициентов и упрощения, в единицах отклика'+'\n'
            +r'\[\fitmath{'+OUTPUTS[i]+r'\approx '+latex+r'}\]'+'\n'
            +r'\begin{tabular}{@{}lll@{}}\toprule MSE validation & MSE test & MSE эталона на test\\\midrule'+'\n'
            +f"{num(w['validation_mse'])} & {num(w['test_mse'])} & {num(r['reference']['test_mse'])}"+r'\\\bottomrule\end{tabular}'+ '\n\\smallskip\n\n'
            +f"Медиана конечных MSE: validation {num(medians['validation'])}, test {num(medians['test'])}."
            +r'\\'+'\n'
            +f"Частота дерева {w['count']}/1024. Различных деревьев {r['post_distinct']}."
            +'\n'+r'\end{frame}'+'\n')

def run():
    items=json.loads((OUT/'winners.json').read_text())
    pairs=list(zip(items[::2],items[1::2]))
    template=(ROOT/'lab04/presentation.tex').read_text().split(r'\graphicspath',1)[0]
    chunks=[template,r'''
\newcommand{\slot}{\mathord{\vcenter{\hbox{\setlength{\fboxsep}{0pt}\fbox{\rule{0pt}{0.56em}\rule{0.56em}{0pt}}}}}}
\newsavebox{\formulabox}
\newcommand{\fitmath}[1]{\sbox{\formulabox}{$\displaystyle #1$}\ifdim\wd\formulabox>\linewidth\resizebox{\linewidth}{!}{\usebox{\formulabox}}\else\usebox{\formulabox}\fi}
\title{Как восстановить уравнение по наблюдениям с помощью GFlowNet}
\subtitle{Лабораторная № 4. Символьная регрессия}
\author{}\institute{Foundation models for spatial-time series}\date{}
\begin{document}
\begin{frame}\maketitle\end{frame}
\begin{frame}{План доклада}\tableofcontents[hideallsubsections]\end{frame}

\section{Постановка и данные}
\begin{frame}{Что получает модель и что мы проверяем}
Для одной задачи даны строки $(X_i,y_i)$. Ищем выражение $g(X;\theta)$, где дерево задаёт операции, а $\theta$ --- числа в его листьях.
\medskip
\begin{enumerate}
\item На шести синтетических задачах известны исходные формулы. Можно проверить и ошибку, и точность восстановления структуры.
\item На пяти физических зависимостях сопоставляем предсказания с измерениями и с физическим эталоном на той же выборке.
\item Для каждой задачи обучаем две политики, меняя только способ расчёта награды. В каждом запуске выбираем дерево из 1024 финальных генераций.
\end{enumerate}
\end{frame}
\begin{frame}{Какие физические задачи решаем}\small
\begin{enumerate}
\item \textbf{Механика.} По координате и скорости предсказываем ускорение пружины и маятника. Эталоны $\ddot q=kq+d\dot q$ и $\ddot q=k\sin q+d\dot q$. Проверка на более поздних фрагментах экспериментальной записи.
\item \textbf{След ротора, лабораторная №~1.} По центральным разностям $u_x,v_y$ предсказываем $w_z$. Для несжимаемой жидкости $w_z=-u_x-v_y$. В одном кадре берём 360 внутренних точек. По времени выделяем 10, 4 и 4 кадра.
\item \textbf{СВЧ-линия, лабораторная №~2.} По частоте $U=f/(10\,\text{ГГц})$ отдельно оцениваем $\alpha(U)$ и $\beta(U)$. У каждого канала свой эталон $a\sqrt U+bU$. ZNA --- обучение, ENA --- выбор, VectorStar --- проверка на той же линии.
\end{enumerate}
\end{frame}

\section{Как генерируется дерево}
\begin{frame}{Как из последовательности токенов получается формула}\small
Состояние --- частично заполненное дерево. Очередной токен занимает первое свободное место при обходе от корня, слева направо. Пример для $ax^2$
\[
\begin{aligned}
\slot &\longrightarrow \times(\slot,\slot)\\
 &\longrightarrow \times(\mathrm{square}(\slot),\slot)\\
 &\longrightarrow \times(\mathrm{square}(x),\slot)\\
 &\longrightarrow \times(\mathrm{square}(x),C_1).
\end{aligned}
\]
Бинарная операция открывает два места, унарная --- одно. Переменная или коэффициент закрывает место. Когда дерево заполнено, подбираем $C_1$ по наблюдениям.
\end{frame}
\begin{frame}{Из каких операций выбирает политика}\small
\[
+,\quad -,\quad \times,\quad \div,\quad (\cdot)^2,\quad
\sqrt{\cdot},\quad \log,\quad \exp,\quad \sin,\quad \cos.
\]
Листья --- переменные задачи и независимые коэффициенты $C_i$. Глубина дерева не превышает 4. Коэффициент разрешён в корне или справа от бинарного узла. Вложенные тригонометрические функции и соседние взаимно обратные операции ограничены маской.
\medskip

Двухслойная LSTM ширины 250 получает токен родителя и корень левой соседней ветви. Скрытое состояние учитывает предысторию. Из допустимых действий берём случайный токен с вероятностью $P_F$.
\end{frame}
\begin{frame}{Как обучается распределение деревьев}\small
При фиксированном порядке обхода обратный шаг единственен: удаляем последний токен. Поэтому $P_B=1$. Для траектории $\tau$ к дереву $G$ используем Trajectory Balance
\[
\mathcal L_{\rm TB}(\tau)=
\left(\log Z+\sum_t\log P_F(a_t\mid s_t)-\log R(G)\right)^2 .
\]
В идеальном балансе вероятность дерева пропорциональна его награде. Для каждой задачи и каждой награды обучаем собственную политику и $Z$.
\medskip

64 шага Adam по 64 дерева, шаг $5\cdot10^{-4}$, seed 17. Константы дерева подбираем BFGS по MSE на train. После обучения ещё 1024 дерева сэмплируем при фиксированных весах.
\end{frame}

\section{Две награды и выбор победителя}
\begin{frame}{Что входит в критерий студента}\small
\[
J=\frac{\mathrm{MSE}_{\rm val}}{\mathrm{mean}(y_{\rm train}^2)}
 +0.002\,|E|+10^{-6}D_{\rm KL}+0.5\,d(G,G^*).
\]
\begin{enumerate}
\item Первый член измеряет ошибку на validation относительно средней энергии обучающего отклика.
\item $|E|$ считает рёбра графа вместе с ребром к выходу.
\item $D_{\rm KL}$ сравнивает оценки коэффициентов до и после зануления заданного входа на тех же откликах.
\item $d$ --- размер симметрической разности множеств сигнатур рёбер, делённый на размер объединения. Для $d$ нужен эталон $G^*$.
\end{enumerate}
\end{frame}
\begin{frame}{Как переносим критерий на новые деревья}\small
\begin{enumerate}
\item Для нелинейных коэффициентов ковариацию оцениваем по якобиану. При интервенции сравниваем общие идентифицируемые параметры на окне до 256 строк с учётом границы кадра.
\item В новых задачах следа и СВЧ-линии исходное вмешательство не задано, поэтому вклад KL равен нулю. Фиксированную единицу эталона отличаем от обучаемого листа $C_i$.
\item Для четырёх эталонов с линейными коэффициентами или без параметров сверили $J$ с исходным кодом студента. Максимальное абсолютное расхождение меньше $7\cdot10^{-11}$.
\end{enumerate}
Граф $G^*$ и validation доступны политике с наградой $J$ при обучении. Test используется после выбора победителя.
\end{frame}
\begin{frame}{Что различается в двух запусках}\small
\[
r_{\rm RMSE}=\frac1{1+\mathrm{RMSE}_{\rm train}},\qquad
r_J=\frac1{1+\sqrt J}.
\]
Обе полезности преобразуем в положительную награду
\[
R=\max\{10^{-12},\;r(0.1+0.9r/b)\},
\]
где $b$ сглаживает лучшие полезности. Невалидный граф получает $10^{-12}$.
\medskip

В каждом запуске отбираем дерево с минимальной MSE на validation среди 1024 финальных генераций. Затем считаем MSE на test, подставляем обученные коэффициенты и упрощаем выражение. Предсказания упрощённой формулы сверены с деревом на всех трёх выборках.
\end{frame}

\section{Результаты на отложенных данных}
''',results_table('Шесть синтетических формул',pairs[:6]),results_table('Пять физических зависимостей',pairs[6:]),r'''
\begin{frame}{Ошибка на отложенном приборе VectorStar}\small
\begin{center}\includegraphics[width=\linewidth]{microwave_residuals.pdf}\end{center}
Для фазового коэффициента относительная ошибка, $\|\hat y-y\|_2/\|y\|_2$, составила $0.0057\%$ с наградой RMSE и $1.81\%$ с $J$. Тригонометрическая формула $J$ даёт систематическое отклонение по частоте.
\end{frame}
\begin{frame}{Какие закономерности удалось восстановить}\small
\begin{enumerate}
\item Для произведения политика с $J$ сгенерировала точное дерево $y\times x$. Его MSE совпала с эталонной. Это дерево встретилось один раз из 1024.
\item На следе ротора политика с RMSE дала в исходных единицах
\[
w_z\approx-u_x-0.99998\,v_y+0.04491~\text{с}^{-1}.
\]
Это согласие с экспериментальным полем после обработки VIC\#. Переоткрытие закона на независимом сыром поле здесь не проверялось.
\item При seed 17 для 10 из 11 задач тестовая MSE ниже у RMSE-награды. Все 22 победителя встретились в своих финальных выборках по одному разу.
\end{enumerate}
\end{frame}
\begin{frame}{Источники}\small
\begin{enumerate}
\item \href{https://arxiv.org/abs/2312.00396}{Li, Marinescu, Musslick. GFN-SR: Symbolic Regression with Generative Flow Networks.}
\item \href{https://github.com/ILIAHHne63/lab4/tree/99df0241b1ead958fddc1383a8747fe9ac6e2c07}{Репозиторий студента. Генератор шести задач, разбиения и реализация критерия $J$.}
\item \href{https://doi.org/10.1126/science.1165893}{Schmidt и Lipson. Экспериментальные механические системы.}
\item \href{https://doi.org/10.1103/9pwb-ky8n}{Hillestad и соавт. След ротора.} \href{https://doi.org/10.18710/SX0ZQT}{Архив измерений DataverseNO.}
\item \href{https://doi.org/10.3390/s23094548}{Hatab и соавт. Измерение постоянной распространения.} \href{https://doi.org/10.3217/6bd26-5cp67}{Архив измерений СВЧ-линии.}
\end{enumerate}
\end{frame}
\section{Приложение. Все 22 дерева}
''']
    conv=shutil.which('rsvg-convert') or str(Path(dot_program()).with_name('rsvg-convert'))
    figures=OUT/'distributions'
    figures.mkdir(exist_ok=True)
    for i,r in enumerate(items):
        if i%2==0:
            pair=[samples(row) for row in items[i:i+2]]
            bounds=common_boundaries(pair)
        histogram=figures/Path(r['tree']).with_suffix('.pdf').name
        medians=distribution_figure(pair[i%2],bounds,histogram)
        svg=OUT/r['tree']
        subprocess.run([conv,'-f','pdf1.5','-o',str(svg.with_suffix('.pdf')),str(svg)],check=True)
        chunks.append(appendix(r,i//2,str(histogram.relative_to(OUT)),medians))
    chunks.append(r'\end{document}')
    residual_figure(items)
    (OUT/'presentation.tex').write_text('\n'.join(chunks)+'\n')
    tex=shutil.which('tectonic') or str(ROOT/'.tools/bin/tectonic')
    subprocess.run([tex,'presentation.tex'],check=True,cwd=OUT)

if __name__=='__main__':run()
