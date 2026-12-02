# Statistical methods in FastESTSFS

`fastestsfs infer` estimates a genome-wide unfolded site-frequency spectrum (SFS) and the probability that the **major population allele** is ancestral. `fastestsfs phylo` calculates the probability of **each of the four nucleotide states at a specified tree node**, conditional on an alignment, a rooted species tree and supplied model parameters. An ancestral nucleotide absent from the sampled population can therefore have positive support in the fixed-tree analysis. Each workflow has its own input requirements, likelihood and parameter interpretation. Machine-readable publication and software records, including the citation keys in the source, are in [REFERENCES.bib](REFERENCES.bib).

## Population inference from allele counts and ordered outgroups

**Observations.** At an admitted site, let $n$ be the number of called focal chromosome copies, $m$ and $u$ the major and minor nucleotides, and $c$ the major count. The focal chromosome total is constant across a fit. The method accepts one, two or three ordered outgroups. The likelihood treats an unobserved outgroup base as providing unit branch evidence. Site configurations carry integer multiplicities, preserving the likelihood of the original admitted observations. [Keightley and Jackson 2018](https://doi.org/10.1534/genetics.118.301120) · [EST-SFS 2.04](https://sourceforge.net/projects/est-usfs/) · [Conversion sources and attribution](NOTICE.md)

**JC and K2 branch weights.** For a branch parameter $k$, let $J$ describe the type of the next change, with zero diagonal. JC assigns each off-diagonal entry $1/3$. K2 assigns $\kappa/(\kappa+2)$ to the transition and $1/(\kappa+2)$ to each transversion. The **2.04 implementation** uses

$$
 M(k)=e^{-k}\left[I+kJ+\tfrac12 k^2J^2\right].
$$

This retains exactly the zero-, one- and two-event terms of the Poisson expansion. Its row sum is $e^{-k}(1+k+k^2/2)$. The accelerated method retains this mass in its branch products. The full stochastic exponential used in fixed-tree reconstruction is specified separately below. [Jukes and Cantor 1969](https://doi.org/10.1016/B978-1-4832-3211-9.50009-7) · [Kimura 1980](https://doi.org/10.1007/BF01731581)

**R6 branch weights.** The upstream six symmetric exchange types are ordered **AT, AC, AG, TC, TG, CG**. Their weights $r_{ij}=r_{ji}$ sum to one over unordered pairs. Five are free. Write $h_{ij}=2kr_{ij}$, $s_i=\sum_{j\ne i}h_{ij}$, and $u_{ij}=h_{ij}/s_i$ for positive exits. A term requiring a zero-rate transition contributes zero. The source function `intfunc` evaluates the two-change factor for exit intensities $a,b$.

$$
 F(a,b)=
 \begin{cases}
 \tfrac12 a^2 e^{-a}, & |a-b|<10^{-6},\\
 ab\,[e^{-a}+(a-b-1)e^{-b}]/(a-b)^2, & \text{otherwise}.
 \end{cases}
$$

Define $C_{ij}=\sum_{v\ne i,\,v\ne j}u_{iv}u_{vj}F(s_i,s_v)$, including the return paths when $i=j$. The off-diagonal branch weight for $i,j$ averages the two directional contributions,

$$
 M_{ij}=\tfrac12\left[h_{ij}(e^{-s_i}+e^{-s_j})+C_{ij}+C_{ji}\right].
$$

All four diagonal entries use the same base-averaged weight $\tfrac14\sum_i(e^{-s_i}+C_{ii})$. This follows `compute_r6_probs`, `p_for_two_changes` and `compute_p_for_branch`. The displayed expression for $F$ is algebraically simplified. The numerical implementation preserves the upstream arithmetic and its near-equal-rate branch. The independent reference records finite-precision error at near-equal rates. [Population source audit in the reference release](REPRODUCIBILITY.md#release-identity)

**From branch weights to probabilities.** For a focal hypothesis $x\in\{m,u\}$, $L_i(x;\theta)$ sums products of the branch weights over internal states compatible with the ordered outgroup observations at pattern $i$. The fixed topologies for one, two and three outgroups have 1, 4 and 16 internal assignments respectively. With $w_i$ the pattern multiplicity, the global fit maximizes

$$
 \sum_{i\,{\rm fixed}} w_i\log L_i(m;\theta)
 +\sum_{i\,{\rm segregating}}w_i\log[(L_i(m;\theta)+L_i(u;\theta))/2].
$$

EST-SFS then holds the fitted branches and substitution parameters fixed. For each segregating major-count class $c$, it maximizes $\sum_{i:c_i=c}w_i\log[p_c L_i(m)+(1-p_c)L_i(u)]$. The site's major-ancestral posterior is $q_i=p_c L_i(m)/[p_c L_i(m)+(1-p_c)L_i(u)]$. The implementation uses the upstream GSL simplex, starting points, seed behavior and restart selection. The fitted SFS assigns $N_c p_c$ of the class’s $N_c$ sites to bin $n-c$, and $N_c(1-p_c)$ to bin $c$. Both terms occupy the same bin at a half-frequency tie. [Keightley and Jackson 2018](https://doi.org/10.1534/genetics.118.301120) · [Nelder and Mead 1965](https://doi.org/10.1093/comjnl/7.4.308) · [GSL simplex implementation](https://www.gnu.org/software/gsl/doc/html/multimin.html)

For the population-fixed class, EST-SFS 2.04 uses $\log[p_n L_i(m)]$ when the first outgroup matches the fixed base and $\log[(1-p_n)L_i(u)]$ otherwise. The nominal minor base follows upstream ordering. The reported site-level probability for a fixed row is the sentinel one. Consequently, summing site posteriors and calculating the fitted fixed-class spectrum give different quantities. [Upstream conventions](https://sourceforge.net/projects/est-usfs/)

## Marginal inference on a supplied species tree

**Leaf observations and substitutions.** Every alignment site has one IUPAC observation per tip in a fixed order. The leaf likelihood for state $a$ is the indicator that the observation permits $a$. Missing data, gaps and fully unknown bases allow all four states. Ambiguity codes provide subset evidence. Raw gap and unknown categories are retained in the site records. Indexed aligned FASTA keeps the input column order. A focal gap has an alignment column and a null reference position. [Nucleotide nomenclature](https://doi.org/10.1093/nar/13.9.3021)

Let $\pi$ be the stationary base frequencies and $s_{ab}=s_{ba}$ the relative exchangeabilities. Set $Q_{ab}=s_{ab}\pi_b$ for $a\ne b$, set $Q_{aa}=-\sum_{b\ne a}Q_{ab}$, and rescale $Q$ so that $-\sum_a\pi_a Q_{aa}=1$. Branch lengths $t$ are in expected substitutions per site. The edge transition matrix is $P(t)=e^{tQ}$. JC69 uses equal frequencies and exchangeabilities, yielding $P_{aa}=1/4+3e^{-4t/3}/4$ and $P_{ab}=(1-e^{-4t/3})/4$ for different bases. HKY85 multiplies the A↔G and C↔T exchangeabilities by $\kappa$. GTR uses six exchangeabilities in **AC, AG, AT, CG, CT, GT** order. The rate normalization absorbs their common scale. The supplied branch lengths, topology, substitution parameters and one rate class define each run. [Jukes and Cantor 1969](https://doi.org/10.1016/B978-1-4832-3211-9.50009-7) · [Hasegawa, Kishino and Yano 1985](https://doi.org/10.1007/BF02101694) · [Lanave et al. 1984](https://doi.org/10.1007/BF02101990) · [Tavaré 1986](https://www.columbia.edu/cu/simontavare/allstpapers.html)

**Inside and outside probabilities.** For edge $v\to u$, define its message $B_{vu}(a)=\sum_b P_{vu}(a,b)L_u(b)$. Upward pruning gives $L_v(a)=\prod_{u\in C(v)}B_{vu}(a)$ at an internal node with children $C(v)$. The likelihood is $Z=\sum_a\pi_aL_{\rm root}(a)$. Starting with $D_{\rm root}=\pi$, propagate the outside likelihood by

$$
 E_{v\setminus u}(a)=D_v(a)\prod_{w\in C(v),\,w\ne u}B_{vw}(a),\qquad
 D_u(b)=\sum_a E_{v\setminus u}(a)P_{vu}(a,b).
$$

The node marginal is $D_v(a)L_v(a)/Z$. The parent–child joint is $E_{v\setminus u}(a)P_{vu}(a,b)L_u(b)/Z$. Summing its off-diagonal cells gives the probability of **different endpoint states**, allowing any number of changes along the edge under the CTMC. If all tips are uninformative, node marginals equal the stationary distribution. A pattern with zero total likelihood has undefined posterior probabilities and is marked impossible. An ancestral base can have positive posterior probability even when it is absent among the observed tips. [Felsenstein 1981](https://doi.org/10.1007/BF01734359) · [Yang, Kumar and Nei 1995](https://doi.org/10.1093/genetics/141.4.1641) · [Sum-product on trees](https://doi.org/10.1109/18.910572)

**Numerical evaluation and pattern reuse.** JC69 uses `expm1` for short branches. The native transition routine evaluates HKY85/GTR by uniformization. With $\lambda=\max_i(-Q_{ii})$ and $R=I+Q/\lambda$, $P(t)=e^{-\lambda t}\sum_{j\ge0}(\lambda t)^j R^j/j!$. It shortens the interval to a Poisson mean of at most 0.5, sums through term 32, and squares back to the requested length. The Poisson tail on the shortened interval is below $9\times10^{-48}$. Squaring renormalizes each row. When every entry is within a relative $10^{-16}$ of its stationary value, the routine returns stationary rows. The host computes branch matrices using long-double intermediates. For entries below the normal binary64 range it also retains the log of the positive transition before conversion, including entries whose linear binary64 representation rounds to zero. A platform with too little exponent range raises an explicit error for an unresolved positive transition. The independent SciPy qualification oracle uses the analytical JC69 formula and a matrix exponential for HKY85/GTR. Log-space messages, maximum-shifted normalization, and special handling for sparse transition matrices preserve informative likelihoods on deep trees. Repeated **complete** tip-mask columns share a per-pattern likelihood and requested posterior vectors. The writer expands the per-batch pattern map to alignment-column order and keeps the original observations. The repeat principle also underlies published subtree-repeat algorithms. [Jensen 1953](https://doi.org/10.1080/03461238.1953.10419459) · [Al-Mohy and Higham 2009](https://doi.org/10.1137/09074721X) · [Blanchard, Higham and Higham 2021](https://doi.org/10.1093/imanum/draa038) · [Kobert, Stamatakis and Flouri 2017](https://doi.org/10.1093/sysbio/syw075)

## Focal paths and storage

Focal output includes the internal nodes on each requested tip-to-root path. Calibrated ages annotate those original nodes in the user-supplied units. Branch lengths in expected substitutions per site remain the inputs to the transition model. The Parquet writer stores four IEEE 754 binary64 values per requested node and uses lossless Zstandard compression. No probability is rounded for serialization. [Zstandard format](https://doi.org/10.17487/RFC8878)

The model equations, original copyrights and sources are retained from [FastESTSFS 0.3.0](REPRODUCIBILITY.md). [References](REFERENCES.bib) · [Attribution](NOTICE.md) · [Third-party terms](THIRD_PARTY_NOTICES.md)
