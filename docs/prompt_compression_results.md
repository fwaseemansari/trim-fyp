% Needs in the preamble: \usepackage{booktabs} and \usepackage{graphicx}
% Search for "TODO" before using this text.

\subsection{Results on the Full SQuAD v2 Validation Set}
\label{sec:squad-full-results}

Our earlier experiments used a random sample of 300 questions. Following the evaluators' feedback, we repeated
the experiments on the entire SQuAD~v2 validation set, restricted to its 5{,}928 answerable questions (unanswerable
questions have no gold answer, so EM, F1 and answer retention are undefined for them). Every question is run
with and without compression, so all comparisons are paired on the same questions.
Compression splits the context into two-sentence windows, scores each window against the question with one of three
scorers (TF-IDF, bi-encoder, cross-encoder), and keeps the highest-scoring windows, in their original order,
until the token budget set by the compression level (0.3, 0.5 or 0.7) is reached. Because whole windows are kept,
the realised token reduction differs slightly from the nominal level, so we report the measured reduction.
To check that our findings do not depend on one model, every configuration was run with two different LLMs:
\texttt{openai/gpt-oss-20b} served through Groq, and \texttt{gpt-6-luna} through the OpenAI API with reasoning
disabled. Each model is compared only with its own uncompressed baseline. % TODO: add the dates of the runs

\subsubsection{Encoder-only evaluation}

Table~\ref{tab:squad-encoder} reports what each scorer keeps, without any LLM call. \emph{Answer retained} is the
share of questions for which at least one gold answer string is still present in the compressed context.

\begin{table}[ht]
\centering
\caption{Encoder-only evaluation on all 5{,}928 answerable SQuAD~v2 validation questions.}
\label{tab:squad-encoder}
\begin{tabular}{llrrr}
\toprule
Scorer & Level & Token reduction (\%) & Answer retained (\%) & Time (ms/question) \\
\midrule
TF-IDF        & 0.3 & 53.4 & 89.1 & 5.7 \\
TF-IDF        & 0.5 & 47.4 & 91.1 & 5.8 \\
TF-IDF        & 0.7 & 35.7 & 94.1 & 6.0 \\
\midrule
Bi-encoder    & 0.3 & 53.5 & 90.6 & 108.2 \\
Bi-encoder    & 0.5 & 47.6 & 92.6 & 113.9 \\
Bi-encoder    & 0.7 & 35.9 & 95.5 & 116.4 \\
\midrule
Cross-encoder & 0.3 & 52.8 & \textbf{96.2} & 98.8 \\
Cross-encoder & 0.5 & 47.1 & \textbf{97.0} & 110.3 \\
Cross-encoder & 0.7 & 35.6 & \textbf{98.2} & 81.7 \\
\bottomrule
\end{tabular}
\end{table}

The three scorers remove almost the same number of tokens at each level (about 53\%, 47\% and 36\% at levels 0.3, 0.5
and 0.7), so differences between them reflect which text is kept, not how much. The cross-encoder preserves the gold
answer far more often than the other two: at level 0.3 it retains the answer for 96.2\% of questions, against 90.6\%
for the bi-encoder and 89.1\% for TF-IDF. The gap narrows as the budget grows (98.2\% against 95.5\% and 94.1\% at
level 0.7) because a larger budget leaves less to get wrong. The price is encoding time: the two neural scorers take
roughly 80--115\,ms per question on CPU, about twenty times TF-IDF, which is small next to the latency of the LLM call.

\subsubsection{Answer quality with the LLM}

Table~\ref{tab:squad-quality} gives F1 for all nine configurations with both models, and
Table~\ref{tab:squad-em} gives exact match.

\begin{table}[ht]
\centering
\caption{F1 on all 5{,}928 answerable SQuAD~v2 validation questions after compression. $\Delta$F1 is compression
minus the same model's uncompressed baseline on the same questions, computed from unrounded values and shown to four decimals, with a paired
bootstrap 95\% confidence interval; $p$ is from a paired $t$-test, Holm-adjusted over the nine configurations of each model.}
\label{tab:squad-quality}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrcrrrcr}
\toprule
 & & & \multicolumn{4}{c}{Groq (\texttt{gpt-oss-20b})} & \multicolumn{4}{c}{OpenAI (\texttt{gpt-6-luna})} \\
\cmidrule(lr){4-7} \cmidrule(lr){8-11}
Scorer & Level & Token red.\ (\%) & F1 & $\Delta$F1 & 95\% CI & $p$ & F1 & $\Delta$F1 & 95\% CI & $p$ \\
\midrule
\multicolumn{2}{l}{No compression} & -- & 0.8233 & -- & -- & -- & 0.8059 & -- & -- & -- \\
\midrule
TF-IDF        & 0.3 & 53.4 & 0.7656 & $-0.0577$ & $[-0.0663,\ -0.0491]$ & $<$0.001 & 0.7486 & $-0.0572$ & $[-0.0649,\ -0.0496]$ & $<$0.001 \\
TF-IDF        & 0.5 & 47.4 & 0.7804 & $-0.0429$ & $[-0.0509,\ -0.0349]$ & $<$0.001 & 0.7595 & $-0.0464$ & $[-0.0536,\ -0.0391]$ & $<$0.001 \\
TF-IDF        & 0.7 & 35.7 & 0.7975 & $-0.0258$ & $[-0.0333,\ -0.0183]$ & $<$0.001 & 0.7758 & $-0.0301$ & $[-0.0365,\ -0.0238]$ & $<$0.001 \\
\midrule
Bi-encoder    & 0.3 & 53.5 & 0.7755 & $-0.0478$ & $[-0.0558,\ -0.0397]$ & $<$0.001 & 0.7593 & $-0.0465$ & $[-0.0539,\ -0.0390]$ & $<$0.001 \\
Bi-encoder    & 0.5 & 47.6 & 0.7878 & $-0.0355$ & $[-0.0433,\ -0.0280]$ & $<$0.001 & 0.7696 & $-0.0363$ & $[-0.0434,\ -0.0295]$ & $<$0.001 \\
Bi-encoder    & 0.7 & 35.9 & 0.8041 & $-0.0192$ & $[-0.0260,\ -0.0121]$ & $<$0.001 & 0.7843 & $-0.0216$ & $[-0.0278,\ -0.0153]$ & $<$0.001 \\
\midrule
Cross-encoder & 0.3 & 52.8 & 0.8170 & $-0.0063$ & $[-0.0134,\ +0.0009]$ & 0.255 & 0.7993 & $-0.0066$ & $[-0.0125,\ -0.0005]$ & 0.09 \\
Cross-encoder & 0.5 & 47.1 & 0.8197 & $-0.0036$ & $[-0.0103,\ +0.0030]$ & 0.572 & 0.7994 & $-0.0065$ & $[-0.0123,\ -0.0006]$ & 0.09 \\
Cross-encoder & 0.7 & 35.6 & 0.8206 & $-0.0027$ & $[-0.0091,\ +0.0038]$ & 0.572 & 0.8053 & $-0.0006$ & $[-0.0060,\ +0.0047]$ & 0.821 \\
\bottomrule
\end{tabular}}
\end{table}

\begin{table}[ht]
\centering
\caption{Exact match on all 5{,}928 answerable SQuAD~v2 validation questions.}
\label{tab:squad-em}
\begin{tabular}{llrr}
\toprule
Scorer & Level & Groq EM & OpenAI EM \\
\midrule
No compression & -- & 0.6697 & 0.5835 \\
\midrule
TF-IDF        & 0.3 & 0.6248 & 0.5575 \\
TF-IDF        & 0.5 & 0.6439 & 0.5643 \\
TF-IDF        & 0.7 & 0.6544 & 0.5727 \\
\midrule
Bi-encoder    & 0.3 & 0.6365 & 0.5655 \\
Bi-encoder    & 0.5 & 0.6436 & 0.5683 \\
Bi-encoder    & 0.7 & 0.6641 & 0.5815 \\
\midrule
Cross-encoder & 0.3 & 0.6731 & 0.5973 \\
Cross-encoder & 0.5 & 0.6738 & 0.5941 \\
Cross-encoder & 0.7 & 0.6771 & 0.5941 \\
\bottomrule
\end{tabular}
\end{table}

The choice of scorer matters far more than the compression level. TF-IDF and the bi-encoder both lose accuracy
at every level with both models, and every one of these losses is statistically significant ($p<0.001$ after
Holm correction). The loss is largest at level 0.3, where TF-IDF costs about 5.7--5.8 F1 points and the bi-encoder
about 4.7--4.8, and shrinks as the budget grows. The cross-encoder behaves differently. With Groq its F1 is
within 0.6 points of the baseline at every level (0.817, 0.820 and 0.821 against 0.823) and none of the differences is
significant. With OpenAI the loss at levels 0.3 and 0.5 is about 0.7 points; the unadjusted 95\% intervals just exclude zero,
but the Holm-adjusted $p$-value is 0.09, and at level 0.7 the difference is 0.1 points ($p=0.82$). In every case
the confidence intervals bound the cross-encoder's loss at about 1.3 F1 points or less, while removing
36--53\% of the context tokens. The ranking cross-encoder $>$ bi-encoder $>$ TF-IDF holds at all three levels with both
models, which matches the answer-retention ordering in Table~\ref{tab:squad-encoder}.

Both models show the same pattern, so the result does not depend on a single LLM. The absolute scores differ (the
OpenAI model's baseline F1 is 0.806 against 0.823, and its exact match is lower at 0.584 against 0.670), which we
attribute to differences in how the two models phrase their answers; we did not analyse this further. The effect of
compression is nonetheless almost identical in size for the two models.

\subsubsection{Cost and context size}

Table~\ref{tab:squad-efficiency} shows the effect on context length and on the estimated cost of an answer call with
the OpenAI model. Costs are estimated from token counts at list prices, not taken from billing. % TODO: optionally add the real spend from the OpenAI dashboard

\begin{table}[ht]
\centering
\caption{Context size and estimated cost per question with \texttt{gpt-6-luna}, relative to the uncompressed baseline
(mean over 5{,}928 questions; the baseline context is 166 tokens on average).}
\label{tab:squad-efficiency}
\begin{tabular}{llrrr}
\toprule
Scorer & Level & Token reduction (\%) & Context tokens (mean) & Estimated cost reduction (\%) \\
\midrule
TF-IDF        & 0.3 & 53.4 & 70 & 41.5 \\
TF-IDF        & 0.5 & 47.4 & 83 & 35.6 \\
TF-IDF        & 0.7 & 35.7 & 106 & 25.9 \\
\midrule
Bi-encoder    & 0.3 & 53.5 & 70 & 41.5 \\
Bi-encoder    & 0.5 & 47.6 & 83 & 35.7 \\
Bi-encoder    & 0.7 & 35.9 & 106 & 26.0 \\
\midrule
Cross-encoder & 0.3 & 52.8 & 71 & 41.1 \\
Cross-encoder & 0.5 & 47.1 & 84 & 35.4 \\
Cross-encoder & 0.7 & 35.6 & 106 & 25.9 \\
\bottomrule
\end{tabular}
\end{table}

The estimated cost falls by 26--42\%, less than the token reduction, because only the retrieved context is shortened;
the question, the instruction and the generated answer are not. Since the three scorers keep almost the same number of
tokens, they offer the same saving, and the cross-encoder is the only one that delivers it without a measurable loss of accuracy.

\subsubsection{Rewrite compression}

The rewrite method keeps the same selected windows but asks the LLM to turn each dropped window into a short
statement, in the hope of recovering information that plain selection discards. It needs about 2.7 extra LLM calls per
question, so we evaluated it on a fixed random subset of 500 questions (seed 42) with the OpenAI model, using the
cross-encoder at level 0.5, and paired it with plain selection and with the baseline on the same questions.

\begin{table}[ht]
\centering
\caption{Rewrite compared with selection and with no compression on 500 random SQuAD~v2 validation questions
(\texttt{gpt-6-luna}, cross-encoder, level 0.5). Cost is the estimated end-to-end cost per question relative to the
uncompressed baseline, including the rewrite calls.}
\label{tab:squad-rewrite}
\begin{tabular}{lrrrr}
\toprule
Method & EM & F1 & Token reduction (\%) & Cost vs.\ baseline \\
\midrule
No compression        & 0.574 & 0.8089 & -- & 1.00$\times$ \\
Selection (selective) & 0.584 & 0.7923 & 47.1 & 0.65$\times$ \\
Rewrite               & 0.576 & 0.7855 & 45.1 & 3.06$\times$ \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[ht]
\centering
\caption{Paired F1 differences for the 500-question rewrite subset (bootstrap 95\% CI; paired $t$-test, unadjusted).}
\label{tab:squad-rewrite-tests}
\begin{tabular}{lrcr}
\toprule
Comparison & $\Delta$F1 & 95\% CI & $p$ \\
\midrule
Rewrite $-$ selection        & $-0.0069$ & $[-0.0238,\ +0.0100]$ & 0.424 \\
Rewrite $-$ no compression   & $-0.0234$ & $[-0.0450,\ -0.0026]$ & 0.031 \\
Selection $-$ no compression & $-0.0165$ & $[-0.0361,\ +0.0020]$ & 0.095 \\
\bottomrule
\end{tabular}
\end{table}

Rewriting gives no benefit. Its F1 is 0.7 points below that of plain selection, a difference whose confidence interval
spans zero ($p=0.42$), so there is no evidence that rewriting recovers lost accuracy. It does cost much more: the
estimated cost per question is 3.06 times the baseline, about 4.7 times that of selection (0.65 times the baseline),
and the added text makes the context slightly longer (45.1\% token reduction against 47.1\%). This agrees with our
earlier 50-question pilot with the Groq model (a difference of $+0.005$ F1, with a 95\% interval of $-0.049$ to $+0.057$).
We therefore treat rewriting as a negative result: selection with the cross-encoder gives a better trade-off.
Two caveats apply. Only one configuration was tested, and on this subset plain selection loses more against the baseline
(about 1.7 F1 points) than on the full set (about 0.7 points for the same configuration), which we attribute to sampling variation in
a 500-question subset; the rewrite-versus-selection comparison is unaffected because both are measured on the same questions.
The $p$-values in Table~\ref{tab:squad-rewrite-tests} are not corrected for multiple comparisons.