# -*- coding: utf-8 -*-
# Manuscript text. Executed inside paper.py (helpers P, H, EQ, TABLE, FIGURE, BUL and data are in scope).

# ---------- derived numbers ----------
def exp_(a, key="time_exp"):
    v = scal.get(a, {}).get(key, float("nan"))
    return "–" if v != v else f"{v:.2f}"

n_pairs = {r["n"]: r for r in extra["pops"] if r["kind"] == "two-blobs"}
pops_syn = [r["frac"] for r in extra["pops"] if r["kind"] == "synthetic-6"]
pops_two = [r["frac"] for r in extra["pops"] if r["kind"] == "two-blobs"]

t_ofjp_15k, m_ofjp_15k = pt("OFJP", 15000)
t_as_15k, m_as_15k = pt("aScan", 15000)
t_rs_200k, m_rs_200k = pt("RSFJP", 200000)
t_dp_200k, m_dp_200k = pt("DP-FJP", 200000)
t_dt_2m, m_dt_2m = pt("DT-FJP", 2000000)
t_dt_200k, m_dt_200k = pt("DT-FJP", 200000)
t_fjp_1k, m_fjp_1k = pt("FJP", 1000)
t_mfjp_4k, m_mfjp_4k = pt("MFJP", 4000)
t_mfjp_1k, _ = pt("MFJP", 1000)
t_ofjp_1k, _ = pt("OFJP", 1000)
t_dp_10k, m_dp_10k = pt("DP-FJP", 10000)
t_ofjp_10k, m_ofjp_10k = pt("OFJP", 10000)
t_rs_10k, m_rs_10k = pt("RSFJP", 10000)

eq_ok = sum(1 for d in Q.values() if all(d.get(k, 1.0) in (1.0, None) for k in ["eq_OFJP", "eq_MFJP", "eq_RSFJP", "eq_DTFJP"]))
n_sets = len(Q)
art = [d for d in Q.values() if d["source"] == "artificial"]
uci = [d for d in Q.values() if d["source"] == "UCI"]

def mean_ari(key, group):
    v = [d[key][0] for d in group if key in d]
    return np.mean(v) if v else float("nan")

ranks = {}
meths = ["FJP", "FJP_NF_tuned", "DBSCAN_tuned", "FNDBSCAN_tuned", "HDBSCAN_tuned", "SingleLink_k"]

# =====================================================================
# Title page
# =====================================================================
P("**Time and space complexity of Fuzzy Joint Points based clustering algorithms: a unified analysis and an experimental comparison on benchmark data sets**",
  align="center", size=15, indent=False, space_after=10)
P("[Author 1]^{a,*}, [Author 2]^{b}", align="center", indent=False)
P("^{a} [Department, University, City, Country]   ^{b} [Department, University, City, Country]", align="center", size=9.5, indent=False)
P("^{*} Corresponding author. E-mail address: [e-mail]", align="center", size=9.5, indent=False, space_after=10)

AUTO_MATH[0] = False
P("**Highlights**", indent=False)
BUL([
    "A unified worst-case time and space analysis of seven FJP-based algorithms.",
    "The FJP closure is shown to be fully encoded by a Euclidean minimum spanning tree.",
    "TC-heap makes Θ(n²) heap deletions, so OFJP runs in O(n² log n), not O(n²).",
    "A dense-Prim FJP reaches O(n²) time and O(n) space simultaneously.",
    "Benchmarks on 26 data sets and up to 2×10⁶ points confirm the analysis.",
])

P("**Abstract**", indent=False)
P("The Fuzzy Joint Points (FJP) method is a parameter-free, neighbourhood-based fuzzy clustering approach that "
  "extracts the clustering partition from the max–min transitive closure of a fuzzy neighbourhood relation. "
  "Since its introduction, a family of algorithms has been proposed to make the method practical: Modified FJP, "
  "Optimal-time FJP (OFJP), the αScan heuristic and the Reduced-Space FJP (RSFJP). Their complexities were reported "
  "in separate studies, under different assumptions and on different hardware. This paper gives a unified analysis of "
  "the time and space complexity of these algorithms together with FN-DBSCAN, Landmark FN-DBSCAN and NRFJP, and "
  "compares them experimentally with DBSCAN, HDBSCAN and single-linkage clustering under one controlled protocol. "
  "We show that every distinct value of the FJP transitive closure is the weight of an edge of a Euclidean minimum "
  "spanning tree, so that FJP equals a single-linkage dendrogram cut at its maximal gap. Two consequences follow. "
  "First, the TC-heap procedure used in OFJP removes Θ(n²) elements from its heap, which makes it O(n² log n) rather "
  "than O(n²). Second, a dense-Prim implementation attains O(n²) time and O(n) space at the same time, and a "
  "Delaunay-based variant runs in O(n log n) time for planar data. Experiments on 16 artificial and 10 UCI benchmark "
  f"data sets and on synthetic data with up to 2×10⁶ points confirm the analysis: the empirical time exponents are "
  f"{exp_('FJP')} (FJP), {exp_('MFJP')} (MFJP), {exp_('OFJP')} (OFJP), {exp_('RSFJP')} (RSFJP) and {exp_('DT-FJP')} (Delaunay FJP), "
  "and the linear-space variants cluster 2×10⁵ points with about 10 MB of working memory. "
  "We close with recommendations on which FJP algorithm to use for a given data size and dimension.", indent=False)
P("*Keywords:* Fuzzy joint points; Fuzzy neighbourhood relation; Density-based clustering; Computational complexity; "
  "Minimum spanning tree; Space efficiency", indent=False)

AUTO_MATH[0] = True
# =====================================================================
H("1. Introduction")
P("Clustering groups unlabelled observations so that objects in the same group are similar and objects in different groups "
  "are dissimilar. Among the many paradigms, density- or neighbourhood-based methods such as DBSCAN [1], OPTICS [2] and "
  "HDBSCAN [3] are attractive because they find clusters of arbitrary shape and do not require the number of clusters in "
  "advance. Their weakness is the sensitivity to the neighbourhood parameters, typically a radius ε and a minimum number of "
  "points MinPts, which must be tuned to the scale and density of each data set.")
P("The Fuzzy Joint Points (FJP) method [5–7] addresses this weakness by replacing the crisp ε-neighbourhood with a fuzzy "
  "neighbourhood relation and by scanning all of its α-levels. The partition chosen is the one that stays unchanged over the "
  "widest interval of α, which is obtained from the max–min transitive closure of the fuzzy relation. FJP therefore needs no "
  "user parameter. Several algorithms grew out of this idea: the Noise-Robust FJP (NRFJP) [6], Fuzzy Neighbourhood DBSCAN "
  "(FN-DBSCAN) [8], Modified FJP (MFJP) [9], the Optimal-time FJP (OFJP) and the αScan heuristic [10], a bound on the αScan "
  "parameter [11,13], the Reduced-Space FJP (RSFJP) [12], and distributed, GPU and parallel implementations [14,15,20]. Related fuzzy "
  "density-based methods include Scalable FN-DBSCAN [18], Landmark FN-DBSCAN [19] and FN-DBSCAN with automatic parameter "
  "estimation [17].")
P("The computational cost of FJP has been the main obstacle to its use, and each of these papers improved one aspect of it. "
  "The complexities, however, were derived under different assumptions (for example, whether the dimension d is counted, "
  "or whether the critical α is obtained by sorting), the experiments were run on different machines, and time and memory "
  "were never compared side by side for the whole family. As a result it is not easy to answer a practical question such as: "
  "*which FJP algorithm should be used for 10⁵ points in 8 dimensions, and how much time and memory will it need?*")
P("This paper answers that question. Its contributions are the following.")
BUL([
    "**A unified complexity analysis.** We derive the worst-case time and space complexity of FJP, MFJP, OFJP, αScan, RSFJP, "
    "NRFJP, FN-DBSCAN and Landmark FN-DBSCAN in a single computational model that includes the dimension d (Section 4, Table 2).",
    "**A structural characterisation.** We show that the set of distinct values of the FJP transitive closure equals the set of "
    "edge weights of a Euclidean minimum spanning tree (plus the trivial level α = 1). FJP is therefore a single-linkage "
    "dendrogram [4] cut at its maximal gap, and the result does not depend on the normalising constant d_{max} (Section 4.3).",
    "**Corrections and refinements.** The TC-heap procedure inside OFJP needs Θ(n²) heap deletions, so OFJP as published runs in "
    "O(n² log n) time; we measure the number of deletions directly. A dense (array-based) Prim implementation of FJP attains "
    "O(n²d) time and O(n) working space simultaneously, and for d ≤ 3 an exact Delaunay-based variant runs in O(n log n) "
    "expected time (Section 4.4).",
    "**A controlled experimental comparison.** All FJP-family algorithms are implemented in one compiled code base and "
    "compared with DBSCAN, FN-DBSCAN, HDBSCAN and single linkage on 26 benchmark data sets and on synthetic data with up to "
    "2×10⁶ points, measuring CPU time, peak memory and clustering agreement (Sections 5–6).",
])
P("The rest of the paper is organised as follows. Section 2 reviews the literature. Section 3 recalls the definitions. Section 4 "
  "contains the complexity analysis. Section 5 describes the experimental protocol and Section 6 the results. Section 7 "
  "discusses practical recommendations and limitations, and Section 8 concludes.")

# =====================================================================
H("2. Literature review")
H("2.1. Density-based and graph-based clustering", 2)
P("DBSCAN [1] defines a cluster as a maximal set of density-connected points with respect to a radius ε and a threshold MinPts. "
  "With a spatial index its average running time is often quoted as O(n log n), but its worst-case time is Θ(n²) [46], and "
  "for d ≥ 3 exact DBSCAN cannot be solved in o(n^{4/3}) time unless Hopcroft's problem is solved faster than currently known [47]. "
  "OPTICS [2] orders the points by reachability distance and so covers a range of ε values. HDBSCAN [3,44] builds a "
  "hierarchy from the minimum spanning tree of the mutual reachability graph and extracts the most stable clusters. "
  "Single-linkage clustering is equivalent to cutting a minimum spanning tree (MST) [4,24], and the SLINK algorithm [51] "
  "computes the single-linkage hierarchy in O(n²) time and O(n) space. Zahn [24] proposed removing \"inconsistent\" MST edges "
  "to detect gestalt clusters, which is close in spirit to the FJP rule studied here. Fuzzy partitioning methods such as fuzzy "
  "c-means [45] are outside the scope of this paper; a software overview of fuzzy clustering is given in [50].")
H("2.2. The FJP method and its algorithms", 2)
P("Nasibov and Ulutagay introduced the FJP method in [5,6] and gave its full treatment, including the validity index $V_{FJP}$, "
  "in [7]. Data points are represented as conical fuzzy points, two points are $\\alpha$-neighbours when their fuzzy neighbourhood "
  "degree is at least $\\alpha$, and two points are fuzzy $\\alpha$-joint points when they are linked by a chain of $\\alpha$-neighbours. "
  "Because the $\\alpha$-joint relation is described by the max–min transitive closure $\\hat{T}$ of the fuzzy relation $T$, every "
  "$\\alpha$-level of $\\hat{T}$ gives a partition. FJP selects the $\\alpha$ whose partition is stable over the largest interval. The "
  "original algorithm computes $\\hat{T}$ by $n-2$ max–min compositions and iterates over the merge levels, which gives $O(n^4)$ time [10]. "
  "Ulutagay [16] studied the cluster structure produced by FJP: she showed that the largest intra-cluster distance $d^{in}_{\\max}(\\alpha)$ and "
  "the smallest inter-cluster distance $d^{out}_{\\min}(\\alpha)$ are monotone in $\\alpha$, and gave sufficient conditions, in terms of "
  "the ratios of $d^{in}_{\\max}$, $d^{out}_{\\min}$ and $d^{out}_{\\max}$, under which FJP returns a given partition as the optimal one.")
P("NRFJP adds a noise-handling step based on fuzzy neighbourhood cardinalities [6,7]. FN-DBSCAN [8] combines the speed of "
  "DBSCAN with the fuzzy neighbourhood cardinality used in NRFJP; its straightforward implementation runs in $O(n^2)$ time [8,19]. "
  "Parker et al. [18] proposed Scalable FN-DBSCAN, and Liu et al. [19] introduced Landmark FN-DBSCAN, which summarises the data by "
  "$m$ landmarks and runs in $O(mn+m^2)$ time and linear space. Yaşar et al. [17] estimated the FN-DBSCAN parameters automatically. "
  "Atilgan, Tezel and Nasiboglu [20] showed in this journal how FN-DBSCAN can be implemented efficiently: a k-d tree built for the "
  "distance $d_{\\varepsilon_1}$ that corresponds to the membership level $\\varepsilon_1$ (for the linear membership function, "
  "$d_{\\varepsilon_1}=d_{\\max}(1-\\varepsilon_1)$) reduces each neighbourhood query to logarithmic time, a disjoint-set structure "
  "replaces the seed queue, and the quadratic computation of $d_{\\max}$ is replaced by a linear-time surrogate $d_{sup}$, the distance "
  "between the vectors of coordinate-wise minima and maxima. Their lock-based parallel version, run on 32 processing units with up "
  "to $10^5$ points, achieved speed-ups between 2 and 850 over a straightforward implementation. Recently, Bedalli et al. [21] "
  "proposed a fuzzy DBSCAN variant for dense data sets.")
P("Ulutagay and Nasibov [9] proposed MFJP, which computes $\\hat{T}$ by repeated squaring ($\\lceil \\log_2 (n-1) \\rceil$ "
  "compositions) and reads the critical $\\alpha$ directly from the sorted distinct values of $\\hat{T}$, reducing the time to "
  "$O(n^3 \\log n)$. Nasibov et al. [10] replaced the closure computation by the optimal algorithm of Lee [22] for fuzzy similarity "
  "matrices (procedure TC-heap) and the sorting step by a linear-time maximum-gap procedure (MaxGap), and called the result "
  "Optimal-time FJP (OFJP), with a claimed $O(n^2)$ time. In the same paper they proposed $\\alpha$Scan, which scans the "
  "$\\alpha$-levels of $T$ with a fixed step $\\Delta\\alpha$ and finds connected components, at $O(rn^2)$ time for "
  "$r=\\lceil 1/\\Delta\\alpha \\rceil$ levels. Nasibov and Atilgan [11] proved that a $\\Delta\\alpha$ that reproduces the FJP "
  "partition always exists and gave an upper bound on it, and studied the choice of $\\Delta\\alpha$ empirically in [13].")
P("All of these algorithms store $n \\times n$ matrices and need $\\Theta(n^2)$ memory; the experiments in [10,11] stopped at about "
  "$10^4$ points because of the 4 GB memory of the test machine. Atilgan and Nasibov [15] were the first to address this "
  "limitation. They observed that a coarse precision (one byte per matrix cell) is sufficient for the fuzzy relation, and proposed "
  "a distributed FJP that sorts the data along one attribute, splits it into $k$ consecutive subsets, clusters each subset "
  "with FJP, and merges local clusters whose border points, obtained from generalised $\\alpha$-shapes (called $r$-shapes), are "
  "neighbours. Each local clustering then needs $O((n/k)^2)$ space, but the choice of the disc radius $r$ and the equivalence "
  "with the global FJP partition were left open, and no experiments were reported. Atilgan and Nasibov [12] later observed that "
  "$\\hat{T}$ is determined by an MST of the distance graph [23] and proposed RSFJP, which builds the MST with Prim's algorithm [25] "
  "and a binary heap in $O(n^2 \\log n)$ time and $O(n)$ space, and clustered $5\\times 10^5$ points with less than 150 MB of "
  "memory. A CUDA implementation of FJP with an 8$\\times$ speed-up over the serial code was reported in [14].")
P("Table 1 summarises the FJP-related literature. To the best of our knowledge no previous study compares the time and the "
  "space of the whole family under one protocol, and the link between FJP and single linkage has not been used to bound the "
  "complexity of OFJP or to design faster exact variants.")
TABLE("**Table 1.** Chronological overview of FJP-based clustering algorithms and closely related work.",
      ["Year", "Reference", "Contribution", "Stated time", "Stated space"],
      [["2005–07", "Nasibov & Ulutagay [5–7]", "FJP method, NRFJP, validity index $V_{FJP}$", "$O(n^4)$ [10]", "$O(n^2)$"],
       ["2009", "Nasibov & Ulutagay [8]", "FN-DBSCAN, robustness of neighbourhood relations", "$O(n^2)$", "$O(n^2)$"],
       ["2010", "Parker et al. [18]", "Scalable FN-DBSCAN", "–", "–"],
       ["2013", "Ulutagay & Nasibov [9]", "Modified FJP (repeated squaring, sorted $\\alpha$)", "$O(n^3 \\log n)$", "$O(n^2)$"],
       ["2013", "Liu et al. [19]", "Landmark FN-DBSCAN", "$O(mn+m^2)$", "$O(n+m)$"],
       ["2013", "Ulutagay [16]", "Cluster-structure theorems for FJP", "–", "–"],
       ["2015", "Nasibov et al. [10]", "OFJP (TC-heap + MaxGap) and $\\alpha$Scan", "$O(n^2)$; $O(rn^2)$", "$O(n^2)$"],
       ["2015–16", "Nasibov & Atilgan [11,13]", "Existence and bound of the $\\alpha$Scan parameter", "–", "–"],
       ["2016", "Atilgan & Nasibov [15]", "Distributed FJP with $r$-shape merging", "–", "$O((n/k)^2)$ per subset"],
       ["2019", "Atilgan & Nasibov [12]", "RSFJP (MST, Prim + heap)", "$O(n^2 \\log n)$", "$O(n)$"],
       ["2019", "Atilgan et al. [14]", "GPU (CUDA) FJP", "–", "–"],
       ["2019", "Yaşar et al. [17]", "FN-DBSCAN-GM (automatic parameters)", "–", "–"],
       ["2021", "Atilgan et al. [20]", "FN-DBSCAN with k-d tree and disjoint sets; parallel version", "$O(n \\log n)$ avg.", "–"],
       ["2025", "Bedalli et al. [21]", "Fuzzy DBSCAN for dense data", "–", "–"]],
      widths=[1.6, 3.4, 5.8, 2.6, 2.6])

# =====================================================================
H("3. Preliminaries")
P("Let $X=\\{x_1,\\ldots,x_n\\}\\subset E^d$ and let $d(\\cdot,\\cdot)$ be the Euclidean distance. Following [7,10] we recall the main notions.")
P("**Definition 1 (Conical fuzzy point).** A conical fuzzy point $P=(p,R)\\in F(E^d)$ has the membership function", indent=False)
EQ("\\mu_P(x)=\\begin{cases} 1-\\dfrac{d(x,p)}{R}, & d(x,p)\\le R,\\\\ 0, & \\text{otherwise.}\\end{cases}", 1)
P("**Definition 2 (Fuzzy neighbourhood relation).** For conical fuzzy points $X_i=(x_i,R)$, the relation is "
  "$T(X_i,X_j)=1-d(x_i,x_j)/(2R)$. With $R=d_{\\max}/2$, where $d_{\\max}=\\max_{i,j} d(x_i,x_j)$, this becomes", indent=False)
EQ("t_{ij}=T(X_i,X_j)=1-\\frac{d(x_i,x_j)}{d_{\\max}},\\quad i,j=1,\\ldots,n.", 2)
P("**Definition 3 (Max–min composition and transitive closure).** For relations $A$, $B$ on $X$,", indent=False)
EQ("(A\\circ B)_{ij}=\\max_{k}\\min\\{a_{ik},b_{kj}\\},", 3)
P("and the max–min transitive closure is $\\hat{T}=T\\cup T^2\\cup\\cdots\\cup T^n\\cup\\cdots$, where $T^k=T\\circ T^{k-1}$. "
  "Since $T$ is reflexive, $\\hat{T}=T^{n-1}$ [9].", indent=False)
P("**Definition 4 (Fuzzy $\\alpha$-joint points).** $X_i$ and $X_j$ are $\\alpha$-neighbours if $t_{ij}\\ge\\alpha$, and fuzzy "
  "$\\alpha$-joint points if there is a chain of $\\alpha$-neighbours between them. They are $\\alpha$-joint points if and only if "
  "$\\hat{T}(X_i,X_j)\\ge\\alpha$ [7].", indent=False)
P("**The FJP rule.** Let $1=\\alpha_0>\\alpha_1>\\cdots>\\alpha_h$ be the distinct values of $\\hat{T}$. The $\\alpha$-levels of "
  "$\\hat{T}$ for $\\alpha\\in\\left(\\alpha_{i+1},\\alpha_i\\right]$ all give the same partition [9]. FJP chooses", indent=False)
EQ("z=\\operatorname{arg\\,max}_{0\\le i<h}\\left(\\alpha_i-\\alpha_{i+1}\\right)", 4)
P("and returns the partition at $\\alpha_z$, i.e. the partition that is stable over the widest interval of $\\alpha$. This "
  "maximises the validity function", indent=False)
EQ("V_{FJP}=d^{out}_{\\min}-d^{in}_{\\max},\\qquad d^{in}_{k}=d_{\\max}\\left(1-\\min_{x,y\\in X^k}\\hat{T}(x,y)\\right),", 5)
P("where $d^{in}_{\\max}=\\max_k d^{in}_k$ and $d^{out}_{\\min}=\\min_{i\\ne j} d(X^i,X^j)$ [7,11]. Note that the trivial level "
  "$\\alpha_0=1$, at which every point is its own cluster, is part of the scan in [7,9,10] but not in [12]; we return to this "
  "detail in Section 6.5.", indent=False)
P("**NoiseFilter.** FJP is designed for noise-free data and is usually preceded by a filter [7,10] that removes the points $X_i$ "
  "for which", indent=False)
EQ("\\operatorname{card} N(X_i,\\varepsilon_1)=\\sum_{Y:\\,T(X_i,Y)\\ge\\varepsilon_1} T(X_i,Y)<\\varepsilon_2\\max_{j}\\operatorname{card} N(X_j,\\varepsilon_1).", 6)

# =====================================================================
H("4. Unified complexity analysis")
H("4.1. Computational model", 2)
P("We use the real-RAM model and count arithmetic operations and memory words. Unlike [10,11,20], we keep the dimension $d$ "
  "explicit: a distance evaluation costs $\\Theta(d)$ and the input occupies $\\Theta(nd)$ words. Space is reported as the "
  "*working* space in addition to the input. Unless stated otherwise, bounds are worst-case.")
H("4.2. Algorithm-by-algorithm analysis", 2)
P("**FJP [7].** Computing the distance matrix and $T$ costs $\\Theta(n^2 d)$ time and $\\Theta(n^2)$ space. The closure by the "
  "definition needs $n-2$ max–min compositions of $\\Theta(n^3)$ each, i.e. $\\Theta(n^4)$. The loop over merge levels (Steps 5–7 "
  "in [10]) runs at most $n-1$ times and each iteration costs $O(n^2)$ for the inter-cluster minimum distance and the partition, "
  "which adds $O(n^3)$. The total is $\\Theta(n^4+n^2 d)$ time and $\\Theta(n^2)$ space (two or three $n\\times n$ matrices are "
  "alive at the same time).")
P("**MFJP [9].** Repeated squaring needs $\\lceil\\log_2(n-1)\\rceil$ compositions, $\\Theta(n^3\\log n)$ time. Sorting the at "
  "most $n^2$ entries of $\\hat{T}$ costs $O(n^2\\log n)$. Total: $\\Theta(n^3\\log n+n^2 d)$ time, $\\Theta(n^2)$ space.")
P("**OFJP [10].** OFJP builds $T$, a max-heap of the $n(n-1)/2$ upper-triangle entries, and the closure $\\hat{T}$ with Lee's "
  "algorithm [22] (TC-heap); it then finds $\\alpha_z$ with MaxGap and forms the partition. The heap is built in $O(n^2)$ time, "
  "filling the $n^2$ cells of $\\hat{T}$ costs $O(n^2)$, MaxGap is linear in the number of distinct values, and the final "
  "partition costs $O(n^2)$. The loop of TC-heap, however, deletes the root of the heap until no blank cell remains, and the "
  "number of deletions is not $O(n)$.")
P("**Proposition 1.** *TC-heap performs $\\Theta(n^2)$ heap deletions in the worst case; hence OFJP as published runs in "
  "$\\Theta(n^2\\log n)$ worst-case time.*", indent=False)
P("*Proof.* The loop stops only when the last two blocks of $\\hat{T}$ are joined, i.e. after the largest MST edge $e_{\\max}$ "
  "has been popped. Every pair $(i,j)$ with $t_{ij}>t(e_{\\max})$ is popped before it. If $X$ consists of two groups of $n/2$ "
  "points whose diameters are smaller than the distance between the groups, all $n^2/4-n/2$ intra-group pairs have larger "
  "relation values than every inter-group pair, so $\\Theta(n^2)$ deletions occur, each costing $\\Theta(\\log n)$. □", indent=False)
P(f"Section 6.4 confirms this: the measured number of deletions is {min(pops_syn)*100:.0f}–{max(pops_two)*100:.0f}% of "
  "$n(n-1)/2$ on all instances. An $O(n^2)$ bound for the closure is still attainable, but through an $O(n^2)$ MST (see DP-FJP "
  "below). The heap ($n(n-1)/2$ values and index pairs, about $n^2$ words) coexists first with $T$ and then with $\\hat{T}$, so the "
  "peak working space of OFJP is about $2n^2$ words, i.e. $16n^2$ bytes in double precision.")
P("**$\\alpha$Scan [10].** Building $T$ costs $\\Theta(n^2 d)$. For each of the at most $r=\\lceil 1/\\Delta\\alpha\\rceil$ levels, "
  "the connected components of the $\\alpha$-cut of $T$ are found in $\\Theta(n^2)$ time, giving $O(rn^2+n^2 d)$ time. Because "
  "$T$ is stored, the space is $\\Theta(n^2)$. Note that $T$ could be recomputed on the fly, trading the $\\Theta(n^2)$ space for "
  "$O(rn^2 d)$ time.")
P("**Distributed FJP [15].** With $k$ subsets of size $n/k$, each local FJP (for example OFJP) needs $O((n/k)^2)$ space and "
  "$O((n/k)^2\\log(n/k))$ time, i.e. $O(n^2\\log n/k)$ time in total on one processor or $O((n/k)^2\\log n)$ wall time on $k$ "
  "processors, plus the cost of the $r$-shape computation and of the merging step, which depends on the number of border "
  "points. Storing $T$ with one byte per cell [15] reduces the constant of the space bound by a factor of eight but not its order.")
P("**RSFJP [12].** Prim's algorithm with an indexed binary heap on the complete graph runs in $O(n^2\\log n+n^2 d)$ time and "
  "$O(n)$ space, MaxGap and the tree cut take $O(n)$, and path compression turns the forest into cluster labels in "
  "$O(n\\,\\alpha(n))$ [49], where $\\alpha(\\cdot)$ is the inverse Ackermann function. In practice decrease-key operations are "
  "rare, so the $\\log n$ factor seldom materialises (Section 6.2).")
P("**NRFJP and FN-DBSCAN [7,8,20].** Both compute fuzzy neighbourhood cardinalities. With a full distance matrix this takes "
  "$\\Theta(n^2)$ time and space. With a spatial index, as in [20], the time is $O(n\\log n+\\sum_i|N_{\\varepsilon}(x_i)|)$ on "
  "well-behaved data and the space is $O(n+\\sum_i|N_{\\varepsilon}(x_i)|)$ if neighbour lists are kept; the worst case remains "
  "$\\Theta(n^2)$ for both, and the exact $d_{\\max}$ alone costs $\\Theta(n^2 d)$ unless it is replaced by the linear-time "
  "surrogate $d_{sup}$ [20]. NRFJP inherits the complexity of the FJP algorithm used after filtering.")
P("**Landmark FN-DBSCAN [19].** With $m$ landmarks the time is $O(mn+m^2)$ and the space is $O(n+m)$.")

H("4.3. FJP is a single-linkage cut at the maximal gap", 2)
P("Let $G$ be the complete graph on $X$ with edge weights $w_{ij}=d(x_i,x_j)$, and let $M$ be a minimum spanning tree of $G$.")
P("**Proposition 2.** *For all $i\\ne j$,*", indent=False)
EQ("\\hat{T}_{ij}=1-\\frac{\\delta_{ij}}{d_{\\max}},\\qquad \\delta_{ij}=\\min_{\\pi\\in\\Pi_{ij}}\\max_{(u,v)\\in\\pi} w_{uv}=\\max_{(u,v)\\in M(x_i,x_j)} w_{uv},", 7)
P("*where $\\Pi_{ij}$ is the set of paths between $x_i$ and $x_j$ in $G$ and $M(x_i,x_j)$ is the path between them in $M$ "
  "(the minimax path distance). Consequently the set of distinct values of $\\hat{T}$ is "
  "$\\{1\\}\\cup\\{1-w(e)/d_{\\max}: e\\in M\\}$.*", indent=False)
P("*Proof.* The max–min closure value of a pair is the maximum, over all paths, of the minimum relation value along the path [7]. "
  "Since $t=1-w/d_{\\max}$ is strictly decreasing in $w$, this equals $1-\\delta_{ij}/d_{\\max}$ with $\\delta_{ij}$ the minimax "
  "path distance. The minimax path between two vertices of a graph is realised in any MST [4,23], which gives the first claim. "
  "Every $\\delta_{ij}$ is the weight of some MST edge, and every MST edge $(u,v)$ satisfies $\\delta_{uv}=w(u,v)$, which gives the "
  "second claim. □", indent=False)
P("**Corollary 1.** Let $0=w_0<w_1<\\cdots<w_h$ be the distinct values of $W=\\{0\\}\\cup\\{w(e):e\\in M\\}$. The FJP partition "
  "is obtained by finding", indent=False)
EQ("z=\\operatorname{arg\\,max}_{0\\le i<h}\\left(w_{i+1}-w_i\\right)", 8)
P("and deleting the MST edges heavier than $w_z$. It is the single-linkage dendrogram cut at its maximal gap, and it is "
  "invariant to $d_{\\max}$, which therefore never needs to be computed. MaxGap on the $n$ values of $W$ takes $O(n)$ time [10,29].", indent=False)
P("**Corollary 2 (exact optimality condition).** For the partition $P_{\\mathrm{FJP}}$ returned by FJP, $d^{in}_{\\max}(P_{\\mathrm{FJP}})=w_z$ is the "
  "heaviest MST edge inside the clusters and $d^{out}_{\\min}(P_{\\mathrm{FJP}})=w_{z+1}$ is the lightest MST edge between clusters. Hence a "
  "partition $P$ of $X$ is returned by FJP if and only if $P$ is a single-linkage partition and "
  "$d^{out}_{\\min}(P)-d^{in}_{\\max}(P)$ exceeds every other gap $w_{i+1}-w_i$ (up to ties). The ratio conditions of "
  "Ulutagay [16] are sufficient conditions of this kind, expressed without reference to the MST.", indent=False)
P("Proposition 2 was used implicitly in RSFJP [12] via the min–max closure of the distance relation [23]. Stating it explicitly "
  "has three consequences: (i) it explains why FJP behaves like single linkage, including the chaining effect through bridges "
  "and noise (Section 6.5); (ii) it shows that the full $n\\times n$ matrix $\\hat{T}$ is never needed, so the $\\Omega(n^2)$ "
  "closure cost of OFJP is avoidable; and (iii) any exact EMST algorithm can be plugged into FJP. Corollary 1 also explains the "
  "observation of [15] that the global $d_{\\max}$ can be replaced by a fixed constant such as $\\sqrt{d}$: the partition does not "
  "depend on it.")

H("4.4. Two exact variants that follow from the analysis", 2)
P("**DP-FJP (dense Prim).** Prim's algorithm on a complete graph is optimal with an array instead of a heap: at each of the "
  "$n-1$ steps the key of every vertex outside the tree is updated with the distance to the newly added vertex and the minimum "
  "is selected by a linear scan [26]. Distances are computed on the fly. This gives $\\Theta(n^2 d)$ time and $O(n)$ working "
  "space (keys, parents and the tree), which matches the $\\Omega(n^2)$ lower bound of [10] for algorithms that must inspect every "
  "pair of points, and the $O(n)$ space of RSFJP, at the same time.")
P("**DT-FJP (Delaunay).** For $d=2$ (and, in practice, $d=3$) the Euclidean MST is a subgraph of the Delaunay triangulation, "
  "which has $O(n)$ edges in the plane and can be computed in $O(n\\log n)$ time [27,29]. Running Kruskal's algorithm [48] on "
  "the Delaunay edges and then the FJP rule gives the exact FJP partition in $O(n\\log n)$ time and $O(n)$ space for planar data. "
  "The $\\Omega(n^2)$ bound of [10] thus holds only when the distances are given as a black box; for low-dimensional Euclidean data "
  "it can be beaten. For moderate $d$, dual-tree Borůvka EMST algorithms [28] offer sub-quadratic behaviour in practice.")

TABLE("**Table 2.** Worst-case time and working space of the analysed algorithms ($n$ points in $d$ dimensions; "
      "$r=\\lceil 1/\\Delta\\alpha\\rceil$; $m$ landmarks; $k$ subsets; $|N|$ = total neighbourhood size). † differs from "
      "the complexity stated in the original publication.",
      ["Algorithm", "Parameters", "Time", "Working space", "Output = FJP?"],
      [["FJP [7]", "none", "$\\Theta(n^4+n^2 d)$", "$\\Theta(n^2)$", "yes"],
       ["MFJP [9]", "none", "$\\Theta(n^3\\log n+n^2 d)$", "$\\Theta(n^2)$", "yes"],
       ["OFJP [10]", "none", "$\\Theta(n^2\\log n+n^2 d)$ †", "$\\Theta(n^2)$", "yes"],
       ["$\\alpha$Scan [10]", "$\\Delta\\alpha$", "$O(rn^2+n^2 d)$", "$\\Theta(n^2)$", "for small $\\Delta\\alpha$ [11]"],
       ["Distributed FJP [15]", "$k$, $r$", "$O(n^2\\log n/k)$ + merge", "$O((n/k)^2)$", "not proven"],
       ["RSFJP [12]", "none", "$O(n^2\\log n+n^2 d)$", "$O(n)$", "yes*"],
       ["DP-FJP (this paper)", "none", "$\\Theta(n^2 d)$", "$O(n)$", "yes"],
       ["DT-FJP (this paper)", "none", "$O(n\\log n)$, $d=2$", "$O(n)$", "yes"],
       ["NRFJP [7]", "$\\varepsilon_1$, $\\varepsilon_2$", "$\\Theta(n^2 d)$ + FJP", "as FJP", "after filtering"],
       ["FN-DBSCAN [8,20]", "$\\varepsilon_1$, $\\varepsilon_2$", "$O(n^2 d)$", "$O(n+|N|)$", "no"],
       ["Landmark FN-DBSCAN [19]", "$\\varepsilon_1$, $\\varepsilon_2$, $r$", "$O(mn+m^2)$", "$O(n+m)$", "no"],
       ["DBSCAN [1]", "$\\varepsilon$, MinPts", "$O(n^2 d)$", "$O(n+|N|)$", "no"],
       ["Single linkage (SLINK) [51]", "$k$ or cut", "$\\Theta(n^2 d)$", "$O(n)$", "same tree"]],
      widths=[3.8, 2.2, 4.0, 2.6, 2.5],
      notes="* RSFJP as published omits the trivial level α = 1 from the gap search; the partitions coincide except when "
            "the gap between α = 1 and the first merge level is the largest one (Section 6.5).")

# =====================================================================
H("5. Experimental setup")
H("5.1. Implementations", 2)
P("All FJP-family algorithms (FJP, MFJP, OFJP with TC-heap and MaxGap, αScan, RSFJP with an indexed binary heap, DP-FJP and "
  "DT-FJP) and FN-DBSCAN (with a k-d tree for the neighbourhood queries, as in [20]) were implemented by the authors in Python and compiled to machine code with Numba [33], so that they share "
  "the same distance kernel and constant factors. The pseudo-codes of [7,9,10,12] were followed step by step. DT-FJP uses the "
  "Delaunay triangulation and the MST routine of SciPy [34]. DBSCAN, HDBSCAN and single-linkage (agglomerative) clustering are "
  "taken from scikit-learn 1.9 [32], which implements them in compiled code. Before any measurement, the partitions of FJP, "
  "MFJP, OFJP, RSFJP, DP-FJP and DT-FJP were checked to be identical (adjusted Rand index = 1) on random data sets and on every "
  "benchmark data set where each algorithm could be run.")
H("5.2. Measurement protocol", 2)
P("Every (algorithm, data set) pair was run in a fresh operating-system process. The process loaded the data and compiled the "
  "code on a small sample; immediately before the clustering call it reset the kernel's peak resident-set-size counter (VmHWM, "
  "through /proc/self/clear_refs) and recorded the current RSS, and after the call it read VmHWM again. We report the CPU time of "
  "the clustering call (median of three runs when one run took less than 20–30 s, otherwise one run) and the *peak additional "
  "memory*, i.e. the peak RSS during the call minus the RSS before it. Memory, which is deterministic, was measured in a separate "
  "single run of every configuration that took at most 120 s; for longer runs the value from the timing run is used. All runs used a single thread on an Intel Xeon processor at 2.30 GHz with "
  "15 GB of RAM under Linux; a run was stopped after 900 s or when it exceeded 10.5 GB of memory.")
H("5.3. Data sets", 2)
P("We used 16 artificial two-dimensional benchmark data sets that are standard in the clustering literature [36–43] and 10 real "
  "data sets from the UCI repository [35], all with ground-truth labels (Table 3). The files were taken from the public "
  "clustering-benchmark collection [37]. Every feature was min–max scaled and divided by √d, so that d_{max} ≤ 1, as in [8]. For "
  "the scalability study we generated mixtures of six Gaussian clusters with different spreads in d dimensions (seed 0), with "
  "n from 50 to 2×10⁶ and d from 2 to 128.")
rows = []
for d in Q.values():
    rows.append([d["dataset"], d["source"], f"{d['n']:,}", d["d"], d["k"]])
TABLE("**Table 3.** Benchmark data sets (n = number of points, d = dimension, k = number of classes).",
      ["Data set", "Source", "n", "d", "k"], rows, widths=[3.4, 2.4, 2.0, 1.4, 1.4], size=8)
H("5.4. Parameters and quality measures", 2)
P("FJP, MFJP, OFJP, RSFJP, DP-FJP and DT-FJP have no parameter. αScan was run with Δα = 0.05 as in [10]. For the parametric "
  "methods we report the best adjusted Rand index (ARI) [30] over a grid, which is an optimistic (oracle) setting for them: "
  "DBSCAN with MinPts ∈ {3, 5, 10} and 25 values of ε taken from the k-distance quantiles; FN-DBSCAN with a linear membership "
  "function, 15 radii, ε₁ ∈ {0, 0.3} and ε₂ ∈ {0.02, …, 0.3}; HDBSCAN with min_cluster_size ∈ {5, 10, 20, 40}; NoiseFilter + FJP "
  "(denoted FJP+NF) with ε₁ ∈ {0.90, 0.95, 0.97, 0.98} and ε₂ ∈ {0.05, 0.1, 0.2, 0.3}; and single linkage cut at the true number "
  "of classes. Normalised mutual information (NMI) [31] is reported as a second measure. Noise points are treated as one extra "
  "label. The time and memory measurements on the benchmark data use the best parameters found.")

# =====================================================================
H("6. Results")
H("6.1. Equivalence of the FJP algorithms", 2)
P(f"On all {n_sets} benchmark data sets, the partitions of OFJP (n ≤ 6000), MFJP (n ≤ 1000), RSFJP, DP-FJP and DT-FJP (d ≤ 3) were "
  f"identical (ARI = 1 in every comparison), and so were those of the original FJP on the random test sets. This confirms "
  "Proposition 2 empirically and shows that the differences reported below are differences of cost only.")

H("6.2. Scalability with the number of points", 2)
P("Fig. 1 shows the CPU time and the peak additional memory against n on two-dimensional synthetic data, and Table 4 lists "
  "the empirical exponents obtained by a least-squares fit of log(time) and log(memory) against log n over the largest sizes.")
FIGURE(f"{FIG}/fig_scaling_n.png", "**Fig. 1.** Scalability with n (d = 2, single thread, log–log axes): (a) CPU time, "
       "(b) peak additional memory. Curves stop where the next size exceeded 900 s or 10.5 GB.")
rows = []
theo = {"FJP": ("4", "2"), "MFJP": ("3 (+log)", "2"), "OFJP": ("2 (+log)", "2"), "aScan": ("2", "2"), "RSFJP": ("2 (+log)", "1"),
        "DP-FJP": ("2", "1"), "DT-FJP": ("1 (+log)", "1"), "SingleLink": ("2", "1"), "DBSCAN": ("≤ 2", "≤ 2"),
        "FN-DBSCAN": ("≤ 2", "≤ 2"), "HDBSCAN": ("–", "1")}
for a in ["FJP", "MFJP", "OFJP", "aScan", "RSFJP", "DP-FJP", "DT-FJP", "SingleLink", "DBSCAN", "FN-DBSCAN", "HDBSCAN"]:
    if a not in scal:
        continue
    s = scal[a]
    lab = {"aScan": "αScan (Δα = 0.05)", "SingleLink": "Single linkage"}.get(a, a)
    rows.append([lab, f"{s['n_max']:,}", fmt_t(s["t_at_max"]), fmt_m(s["mem_at_max"]), theo[a][0],
                 exp_(a), theo[a][1], exp_(a, "mem_exp")])
TABLE("**Table 4.** Largest instance solved within the limits, time and memory at that size, and theoretical versus empirical "
      "exponents of n (time ∝ n^{a}, memory ∝ n^{b}); d = 2.",
      ["Algorithm", "largest n", "time (s)", "memory (MB)", "a (theory)", "a (fit)", "b (theory)", "b (fit)"],
      rows, widths=[3.3, 1.8, 1.5, 1.8, 1.7, 1.4, 1.6, 1.4], size=8,
      notes="Memory exponents are fitted only where the measured memory exceeds 1 MB; “–” means the memory stayed below that "
            "level. The DBSCAN and FN-DBSCAN radii were kept fixed while n grew, so their neighbourhoods grow linearly with n.")
P(f"The measurements follow the theory closely. The original FJP needed {fmt_t(t_fjp_1k)} s for n = 1000, and its fitted exponent "
  f"({exp_('FJP')}) is slightly above 4 because the matrices leave the processor cache as n grows. MFJP needed {fmt_t(t_mfjp_4k)} s "
  f"for n = 4000 (exponent {exp_('MFJP')}). OFJP reduced the time by orders of magnitude ({fmt_t(t_ofjp_1k)} s instead of "
  f"{fmt_t(t_mfjp_1k)} s for MFJP at n = 1000) and its exponent ({exp_('OFJP')}) lies, as Proposition 1 predicts, slightly above 2. "
  f"Its memory, however, grew exactly quadratically and reached {fmt_m(m_ofjp_15k)} MB at n = 15 000; by extrapolation, n = 5×10⁴ would need about "
  f"{m_ofjp_15k*(50/15)**2/1024:.0f} GB. αScan with Δα = 0.05 was faster than OFJP ({fmt_t(t_as_15k)} s versus {fmt_t(t_ofjp_15k)} s at n = 15 000) because "
  f"it needs neither the heap nor the closure matrix, but its memory is still quadratic ({fmt_m(m_as_15k)} MB).")
P(f"The linear-space variants change the picture. RSFJP and DP-FJP clustered 2×10⁵ points in {fmt_t(t_rs_200k)} s and "
  f"{fmt_t(t_dp_200k)} s with {fmt_m(m_rs_200k)} MB and {fmt_m(m_dp_200k)} MB of additional memory, respectively. Both have a time "
  f"exponent of about 2 (RSFJP {exp_('RSFJP')}, DP-FJP {exp_('DP-FJP')}): the heap of RSFJP costs little in practice, and the dense "
  f"version is about as fast or faster and simpler. At n = 10 000, OFJP needed {fmt_t(t_ofjp_10k)} s and {fmt_m(m_ofjp_10k)} MB, while DP-FJP "
  f"needed {fmt_t(t_dp_10k)} s and {fmt_m(m_dp_10k)} MB. DT-FJP, the Delaunay variant, has an exponent of {exp_('DT-FJP')} and clustered "
  f"2×10⁶ points in {fmt_t(t_dt_2m)} s ({fmt_t(t_dt_200k)} s for 2×10⁵), using {fmt_m(m_dt_2m)} MB, most of which is the triangulation "
  "itself. Among the baselines, single linkage has the same quadratic profile as DP-FJP, as expected from Proposition 2. DBSCAN and "
  "FN-DBSCAN with a fixed radius were fast for small n but their neighbour lists grew quadratically, and both were stopped by the "
  "memory limit; HDBSCAN scaled almost linearly in memory, but its time grew quadratically on this data and the run with 5×10⁵ points "
  "exceeded 900 s.")

H("6.3. Effect of the dimension", 2)
if scald:
    _d = {a: {p[0]: p for p in scald[a]["pts"]} for a in scald}
    P("Fig. 2 and Table 5 show the time and memory against d for fixed n. For RSFJP and DP-FJP, whose cost is dominated by "
      "Θ(n²) distance evaluations of cost Θ(d), the time stays almost constant up to d = 8 (where loop overhead dominates) and "
      f"then grows roughly linearly, from {fmt_t(_d['DP-FJP'][2][1])} s at d = 2 to {fmt_t(_d['DP-FJP'][128][1])} s at d = 128 for "
      "DP-FJP with n = 20 000. OFJP and αScan compute the distances only once, and the rest of their work does not depend on d; "
      "the time of OFJP even varies non-monotonically with d because the number of TC-heap deletions depends on the cluster "
      "structure rather than on the dimension. The memory of all FJP-family algorithms is independent of d, in agreement with "
      "Table 2 and with the observation in [12]. The k-d-tree-based DBSCAN and HDBSCAN slow down by one order of magnitude between "
      "d = 2 and d = 128, the usual behaviour of spatial indices in high dimension; at d = 128, DP-FJP was faster than HDBSCAN on the "
      "same 20 000 points. DT-FJP is restricted to d ≤ 3 and is not shown.")
    FIGURE(f"{FIG}/fig_scaling_d.png", "**Fig. 2.** Effect of the dimension d at fixed n (single thread): (a) CPU time, "
           "(b) peak additional memory.")
    rows = []
    for a in ["OFJP", "aScan", "RSFJP", "DP-FJP", "DBSCAN", "HDBSCAN"]:
        if a in scald:
            s = scald[a]
            dd = {p[0]: p for p in s["pts"]}
            rows.append([{"aScan": "αScan"}.get(a, a), f"{s['n']:,}"] +
                        [fmt_t(dd[d][1]) if d in dd else "–" for d in [2, 8, 32, 128]] +
                        [fmt_m(dd[d][2]) if d in dd else "–" for d in [2, 128]])
    TABLE("**Table 5.** CPU time (s) and peak additional memory (MB) for selected dimensions.",
          ["Algorithm", "n", "t (d=2)", "t (d=8)", "t (d=32)", "t (d=128)", "mem (d=2)", "mem (d=128)"],
          rows, widths=[2.2, 1.6, 1.6, 1.6, 1.7, 1.8, 1.9, 2.0], size=8)

H("6.4. TC-heap deletions and the αScan parameter", 2)
FIGURE(f"{FIG}/fig_extra.png", "**Fig. 3.** (a) Number of heap deletions made by TC-heap inside OFJP, as a fraction of the "
       "n(n − 1)/2 heap entries. (b) Agreement (ARI) between the αScan partition and the FJP partition as a function of Δα.")
P(f"Fig. 3(a) confirms Proposition 1. On the six-cluster synthetic data, TC-heap deleted {min(pops_syn)*100:.0f}–{max(pops_syn)*100:.0f}% "
  f"of all n(n − 1)/2 entries before T̂ was complete, and on two well-separated groups {min(pops_two)*100:.1f}–{max(pops_two)*100:.1f}%, "
  "which is the n²/4 predicted by the proof. The fraction does not decrease with n, so the number of deletions is Θ(n²) and the "
  "heap contributes a log n factor.")
da = [r for r in extra["dalpha"]]
bad05 = sorted({r["dataset"] for r in da if r["dalpha"] == 0.05 and r["ari_vs_fjp"] < 0.999})
P("Fig. 3(b) shows that αScan reproduces the FJP partition for small Δα on every data set, in line with the existence result "
  f"of [11], but the threshold depends on the data. With Δα = 0.05, the value used in [10], αScan differed from FJP on "
  f"{', '.join(bad05) if bad05 else 'none of the sets'}; with Δα ≥ 0.1 it sometimes returned a single cluster. "
  "Since the time of αScan grows linearly with 1/Δα, a Δα small enough to be safe removes most of its advantage over OFJP "
  "(for the 5000-point synthetic set, αScan with Δα = 0.002 was already slower than OFJP), while DP-FJP is exact and needs "
  "only linear memory.")

H("6.5. Time, memory and clustering quality on the benchmark data sets", 2)
rows = []
algs = ["MFJP", "OFJP", "aScan", "RSFJP", "DP-FJP", "DT-FJP", "DBSCAN", "FN-DBSCAN", "HDBSCAN", "SingleLink"]
for name in Q:
    r = [name, f"{Q[name]['n']:,}"]
    for a in algs:
        r.append(fmt_t(med(name, a, "time")))
    rows.append(r)
TABLE("**Table 6.** CPU time (s) on the benchmark data sets (median of three runs; “–” = not run because of size or dimension).",
      ["Data set", "n", "MFJP", "OFJP", "αScan", "RSFJP", "DP-FJP", "DT-FJP", "DBSCAN", "FN-DB.", "HDB.", "SL"],
      rows, widths=[2.4, 1.2] + [1.18] * 10, size=6.5)
rows = []
for name in Q:
    r = [name]
    for a in ["OFJP", "aScan", "RSFJP", "DP-FJP", "DT-FJP", "DBSCAN", "FN-DBSCAN", "HDBSCAN"]:
        r.append(fmt_m(med(name, a, "mem_mb")))
    rows.append(r)
TABLE("**Table 7.** Peak additional memory (MB) on the benchmark data sets.",
      ["Data set", "OFJP", "αScan", "RSFJP", "DP-FJP", "DT-FJP", "DBSCAN", "FN-DB.", "HDB."],
      rows, widths=[2.6] + [1.6] * 8, size=7)
big = [n for n in Q if Q[n]["n"] >= 8000]
P("Tables 6 and 7 report the cost on the benchmark data. On the small sets (n < 1000) every algorithm except MFJP and the original "
  "FJP finishes in milliseconds, and the differences are of no practical importance. On the four CLUTO sets "
  "(n = 8000–10 000) OFJP and αScan need 0.5–1.5 GB of memory and up to 5 s, whereas RSFJP and DP-FJP need less than a "
  "megabyte of working space and about 0.3 s, and DT-FJP clusters the same sets in a few hundredths of a second. On letter "
  "(n = 20 000, d = 16) the linear-space FJP algorithms ran in about 3 s with roughly 1 MB, comparable to the compiled DBSCAN, "
  "FN-DBSCAN and single-linkage codes.")
rows = []
for name, d in Q.items():
    nt = nontriv.get(name, {})
    rows.append([name, f"{d['FJP'][0]:.2f} ({d['FJP'][2]})",
                 f"{nt.get('ari_nontriv', float('nan')):.2f} ({nt.get('k_nontriv', '–')})",
                 f"{d['FJP_NF_tuned'][0]:.2f}", f"{d['DBSCAN_tuned'][0]:.2f}", f"{d['FNDBSCAN_tuned'][0]:.2f}",
                 f"{d['HDBSCAN_tuned'][0]:.2f}", f"{d['SingleLink_k'][0]:.2f}" if "SingleLink_k" in d else "–"])
rows.append(["Mean (artificial)", f"{mean_ari('FJP', art):.2f}", f"{np.mean([nontriv[n]['ari_nontriv'] for n in nontriv if Q.get(n, {}).get('source') == 'artificial']):.2f}",
             f"{mean_ari('FJP_NF_tuned', art):.2f}", f"{mean_ari('DBSCAN_tuned', art):.2f}", f"{mean_ari('FNDBSCAN_tuned', art):.2f}",
             f"{mean_ari('HDBSCAN_tuned', art):.2f}", f"{mean_ari('SingleLink_k', art):.2f}"])
rows.append(["Mean (UCI)", f"{mean_ari('FJP', uci):.2f}", f"{np.mean([nontriv[n]['ari_nontriv'] for n in nontriv if Q.get(n, {}).get('source') == 'UCI']):.2f}",
             f"{mean_ari('FJP_NF_tuned', uci):.2f}", f"{mean_ari('DBSCAN_tuned', uci):.2f}", f"{mean_ari('FNDBSCAN_tuned', uci):.2f}",
             f"{mean_ari('HDBSCAN_tuned', uci):.2f}", f"{mean_ari('SingleLink_k', uci):.2f}"])
TABLE("**Table 8.** Adjusted Rand index against the ground truth. FJP: any exact FJP algorithm (number of clusters found in "
      "parentheses); FJP*: gap search without the trivial level α = 1, as in RSFJP [12]; FJP+NF: NoiseFilter followed by FJP. "
      "The parametric methods are tuned on the ground truth (oracle setting) and are therefore optimistic.",
      ["Data set", "FJP", "FJP*", "FJP+NF", "DBSCAN", "FN-DBSCAN", "HDBSCAN", "SL (true k)"],
      rows, widths=[2.6, 1.9, 1.9, 1.6, 1.6, 1.8, 1.7, 1.7], size=7.5)
good = [n for n, d in Q.items() if d["FJP"][0] > 0.95]
triv = [n for n, nt in nontriv.items() if not nt["same"]]
P("Table 8 summarises clustering quality. Although quality is not the focus of this study, it explains when the cheap "
  "algorithms are worth using. Without any parameter, FJP recovers the ground truth exactly or almost exactly on "
  f"{', '.join(good)}, i.e. on data sets whose clusters are separated by a clear gap. On data with bridges or background noise "
  "(flame, pathbased, D31 and the CLUTO sets) it behaves like single linkage, as Proposition 2 predicts, and merges clusters "
  "through chains of points. NoiseFilter removes part of this effect (FJP+NF), at the price of two parameters. The tuned "
  "DBSCAN and FN-DBSCAN reach the highest ARI, but only with an oracle choice of two or three parameters per data set; HDBSCAN "
  "lies in between. On the UCI data, where classes overlap, all methods obtain low ARI, and FJP is no exception.")
P(f"A detail of the gap search matters in practice. On {', '.join(triv) if triv else 'no data set'} the largest gap was the one "
  "between the trivial level α = 1 and the first merge level, so FJP, MFJP and OFJP returned one cluster per point, whereas the "
  "gap search of RSFJP [12], which ignores α = 1, returned a non-trivial partition. On letter, which contains many duplicated "
  "points, both rules return the trivial partition because zero-length MST edges create the same level. We therefore recommend "
  "excluding the trivial level, or treating duplicates explicitly, in any FJP implementation for high-dimensional data.")
FIGURE(f"{FIG}/fig_examples.png", "**Fig. 4.** FJP partitions (any exact FJP algorithm) on four planar benchmark sets. "
       "FJP finds the clusters of spiral and smile1 without any parameter, and merges clusters joined by bridges "
       "(aggregation) or embedded in background noise (cluto-t7-10k).", width=16)

# =====================================================================
H("7. Discussion")
H("7.1. Practical recommendations", 2)
BUL([
    "**Do not use FJP or MFJP** beyond a few hundred and a few thousand points, respectively; their polynomial degree makes them "
    "useful only as reference implementations.",
    "**OFJP and αScan** are fast for n ≤ 10⁴, but their Θ(n²) memory limits them to about 1.5×10⁴ points on a 16 GB machine; "
    "αScan additionally requires a safe Δα, which depends on the data and cannot be computed without the closure [11].",
    "**DP-FJP** (or RSFJP) should be the default exact FJP algorithm: it returns the same partition, needs O(n) memory, and "
    "has the optimal Θ(n²d) time for general dimension. DP-FJP is also trivially parallel inside each Prim step, which suits "
    "multi-core and GPU implementations [14].",
    "**DT-FJP** should be used for planar or three-dimensional data; it handles millions of points in seconds. For moderate d, "
    "a dual-tree Borůvka EMST [28] is the natural replacement for the Delaunay step.",
    "**For noisy data**, FJP should be combined with NoiseFilter or replaced by FN-DBSCAN; in both cases the linear-memory, "
    "index-based neighbourhood computation is preferable to a full matrix.",
])
H("7.2. Threats to validity", 2)
P("All algorithms were re-implemented by us in one language and compiled with the same compiler; absolute times differ from "
  "the C implementations of [10–12], but the relative ordering and the exponents are the quantities of interest. The baselines "
  "from scikit-learn are mature compiled implementations and may contain optimisations that ours lack, which makes the "
  "comparison conservative for the FJP family. Memory was measured as the growth of the resident set size, which includes "
  "allocator overhead and is not exact for allocations below about 1 MB. The tuned baselines were optimised on the ground "
  "truth, which favours them over the parameter-free FJP. Finally, the scalability study used Gaussian mixtures; the TC-heap "
  "deletion count and the αScan threshold depend on the cluster structure, as Fig. 3 shows.")

# =====================================================================
H("8. Conclusion")
P("We analysed the time and space complexity of the Fuzzy Joint Points family in a single model and compared the algorithms "
  "under one experimental protocol. The analysis rests on the observation that the FJP transitive closure is encoded by a "
  "Euclidean minimum spanning tree, so that FJP is a single-linkage dendrogram cut at its maximal gap. This explains the "
  "clustering behaviour of the method, shows that the TC-heap step of OFJP performs Θ(n²) heap deletions, and yields two exact "
  "variants: a dense-Prim algorithm with O(n²d) time and O(n) space, and a Delaunay-based algorithm with O(n log n) time for "
  "planar data. The experiments on 26 benchmark data sets and on synthetic data with up to two million points agree with the "
  "theoretical exponents and show that the memory, not the time, is the binding constraint of the matrix-based algorithms. "
  "Future work includes sub-quadratic EMST-based FJP for moderate dimension, a cheaper and safer choice of the αScan step, "
  "parallel implementations of DP-FJP, and gap criteria that are robust to noise and duplicated points.")

H("Data and code availability")
P("The benchmark data sets are publicly available [35,37]. The source code used for the experiments and the raw measurement "
  "files will be made available upon publication.", indent=False)
H("CRediT authorship contribution statement")
P("[To be completed by the authors.]", indent=False)
H("Declaration of competing interest")
P("The authors declare that they have no known competing financial interests or personal relationships that could have "
  "appeared to influence the work reported in this paper.", indent=False)

# =====================================================================
H("References")
REFS = [
 "M. Ester, H.-P. Kriegel, J. Sander, X. Xu, A density-based algorithm for discovering clusters in large spatial databases with noise, in: Proc. 2nd Int. Conf. on Knowledge Discovery and Data Mining (KDD), 1996, pp. 226–231.",
 "M. Ankerst, M.M. Breunig, H.-P. Kriegel, J. Sander, OPTICS: ordering points to identify the clustering structure, in: Proc. ACM SIGMOD Int. Conf. on Management of Data, 1999, pp. 49–60.",
 "R.J.G.B. Campello, D. Moulavi, J. Sander, Density-based clustering based on hierarchical density estimates, in: Advances in Knowledge Discovery and Data Mining (PAKDD 2013), LNCS 7819, Springer, 2013, pp. 160–172.",
 "J.C. Gower, G.J.S. Ross, Minimum spanning trees and single linkage cluster analysis, J. R. Stat. Soc. Ser. C (Appl. Stat.) 18 (1) (1969) 54–64.",
 "E.N. Nasibov, G. Ulutagay, A new approach to clustering problem using the fuzzy joint points method, Autom. Control Comput. Sci. 39 (6) (2005) 8–17.",
 "E.N. Nasibov, G. Ulutagay, On the fuzzy joint points method for fuzzy clustering problem, Autom. Control Comput. Sci. 40 (5) (2006) 33–44.",
 "E.N. Nasibov, G. Ulutagay, A new unsupervised approach for fuzzy clustering, Fuzzy Sets Syst. 158 (19) (2007) 2118–2133.",
 "E.N. Nasibov, G. Ulutagay, Robustness of density-based clustering methods with various neighborhood relations, Fuzzy Sets Syst. 160 (24) (2009) 3601–3615.",
 "G. Ulutagay, E. Nasibov, On fuzzy neighborhood based clustering algorithm with low complexity, Iran. J. Fuzzy Syst. 10 (3) (2013) 1–20.",
 "E. Nasibov, C. Atilgan, M.E. Berberler, R. Nasiboglu, Fuzzy joint points based clustering algorithms for large data sets, Fuzzy Sets Syst. 270 (2015) 111–126.",
 "E.N. Nasibov, C. Atilgan, A note on fuzzy joint points clustering methods for large datasets, IEEE Trans. Fuzzy Syst. 24 (6) (2016) 1648–1653.",
 "C. Atilgan, E.N. Nasibov, A space efficient minimum spanning tree approach to the fuzzy joint points clustering algorithm, IEEE Trans. Fuzzy Syst. 27 (6) (2019) 1317–1322.",
 "E. Nasibov, C. Atilgan, Parameter selection in fuzzy joint points clustering algorithms, in: Proc. 9th Int. Conf. on Application of Information and Communication Technologies (AICT), 2015, pp. 8–11.",
 "C. Atilgan, B.T. Tezel, E. Nasiboğlu, Parallel implementation of fuzzy joint points clustering algorithm on GPU, in: Proc. 4th Int. Conf. on Computer Science and Engineering (UBMK), 2019, pp. 516–519.",
 "C. Atilgan, E.N. Nasibov, A memory efficient distributed fuzzy joint points clustering algorithm, in: Proc. IEEE 10th Int. Conf. on Application of Information and Communication Technologies (AICT), 2016, doi:10.1109/ICAICT.2016.7991729.",
 "G. Ulutagay, Theoretical examination of clustering structure in fuzzy joint points method, in: Proc. Joint IFSA World Congress and NAFIPS Annual Meeting (IFSA/NAFIPS), 2013, pp. 496–501.",
 "F.G. Yaşar, G. Ulutagay, S. Utku, E. Nasiboğlu, On parameter adjustment of the fuzzy neighborhood-based clustering algorithms, Turk. J. Electr. Eng. Comput. Sci. 27 (3) (2019) 2093–2105.",
 "J.K. Parker, L.O. Hall, A. Kandel, Scalable fuzzy neighborhood DBSCAN, in: Proc. IEEE Int. Conf. on Fuzzy Systems (FUZZ-IEEE), 2010, pp. 1–8.",
 "H. Liu, S. Oyama, M. Kurihara, H. Sato, Landmark FN-DBSCAN: an efficient density-based clustering algorithm with fuzzy neighborhood, J. Adv. Comput. Intell. Intell. Inform. 17 (1) (2013) 60–73.",
 "C. Atilgan, B.T. Tezel, E. Nasiboglu, Efficient implementation and parallelization of fuzzy density based clustering, Inf. Sci. 575 (2021) 454–467.",
 "E. Bedalli, R. Rada, L. Sinanaj, Fuzzy density-based clustering in dense datasets: a modified DBSCAN algorithm, in: Proc. RTA-CSIT 2025, CEUR Workshop Proceedings, Vol. 4044, 2025.",
 "H.-S. Lee, An optimal algorithm for computing the max–min transitive closure of a fuzzy similarity matrix, Fuzzy Sets Syst. 123 (2001) 129–136.",
 "J.C. Dunn, Well-separated clusters and optimal fuzzy partitions, J. Cybern. 4 (1) (1974) 95–104.",
 "C.T. Zahn, Graph-theoretical methods for detecting and describing gestalt clusters, IEEE Trans. Comput. C-20 (1) (1971) 68–86.",
 "R.C. Prim, Shortest connection networks and some generalizations, Bell Syst. Tech. J. 36 (6) (1957) 1389–1401.",
 "T.H. Cormen, C.E. Leiserson, R.L. Rivest, C. Stein, Introduction to Algorithms, 3rd ed., MIT Press, Cambridge, MA, 2009.",
 "M.I. Shamos, D. Hoey, Closest-point problems, in: Proc. 16th Annual Symp. on Foundations of Computer Science (FOCS), 1975, pp. 151–162.",
 "W.B. March, P. Ram, A.G. Gray, Fast Euclidean minimum spanning tree: algorithm, analysis, and applications, in: Proc. 16th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining, 2010, pp. 603–612.",
 "F.P. Preparata, M.I. Shamos, Computational Geometry: An Introduction, Springer, New York, 1985.",
 "L. Hubert, P. Arabie, Comparing partitions, J. Classif. 2 (1) (1985) 193–218.",
 "A. Strehl, J. Ghosh, Cluster ensembles – a knowledge reuse framework for combining multiple partitions, J. Mach. Learn. Res. 3 (2002) 583–617.",
 "F. Pedregosa et al., Scikit-learn: machine learning in Python, J. Mach. Learn. Res. 12 (2011) 2825–2830.",
 "S.K. Lam, A. Pitrou, S. Seibert, Numba: a LLVM-based Python JIT compiler, in: Proc. 2nd Workshop on the LLVM Compiler Infrastructure in HPC, 2015, pp. 1–6.",
 "P. Virtanen et al., SciPy 1.0: fundamental algorithms for scientific computing in Python, Nat. Methods 17 (2020) 261–272.",
 "D. Dua, C. Graff, UCI Machine Learning Repository, University of California, Irvine, 2019. http://archive.ics.uci.edu/ml.",
 "P. Fränti, S. Sieranoja, K-means properties on six clustering benchmark datasets, Appl. Intell. 48 (2018) 4743–4759.",
 "T. Barton, Clustering benchmarks, GitHub repository, https://github.com/deric/clustering-benchmark (accessed 8 December 2026).",
 "A. Gionis, H. Mannila, P. Tsaparas, Clustering aggregation, ACM Trans. Knowl. Discov. Data 1 (1) (2007) 4.",
 "C.J. Veenman, M.J.T. Reinders, E. Backer, A maximum variance cluster algorithm, IEEE Trans. Pattern Anal. Mach. Intell. 24 (9) (2002) 1273–1280.",
 "G. Karypis, E.-H. Han, V. Kumar, Chameleon: hierarchical clustering using dynamic modeling, Computer 32 (8) (1999) 68–75.",
 "A.K. Jain, M.H.C. Law, Data clustering: a user's dilemma, in: Pattern Recognition and Machine Intelligence (PReMI 2005), LNCS 3776, Springer, 2005, pp. 1–10.",
 "L. Fu, E. Medico, FLAME, a novel fuzzy clustering method for the analysis of DNA microarray data, BMC Bioinformatics 8 (2007) 3.",
 "H. Chang, D.-Y. Yeung, Robust path-based spectral clustering, Pattern Recognit. 41 (1) (2008) 191–203.",
 "L. McInnes, J. Healy, Accelerated hierarchical density based clustering, in: Proc. IEEE Int. Conf. on Data Mining Workshops (ICDMW), 2017, pp. 33–42.",
 "J.C. Bezdek, Pattern Recognition with Fuzzy Objective Function Algorithms, Plenum Press, New York, 1981.",
 "E. Schubert, J. Sander, M. Ester, H.-P. Kriegel, X. Xu, DBSCAN revisited, revisited: why and how you should (still) use DBSCAN, ACM Trans. Database Syst. 42 (3) (2017) 19.",
 "J. Gan, Y. Tao, DBSCAN revisited: mis-claim, un-fixability, and approximation, in: Proc. ACM SIGMOD Int. Conf. on Management of Data, 2015, pp. 519–530.",
 "J.B. Kruskal, On the shortest spanning subtree of a graph and the traveling salesman problem, Proc. Amer. Math. Soc. 7 (1) (1956) 48–50.",
 "R.E. Tarjan, Efficiency of a good but not linear set union algorithm, J. ACM 22 (2) (1975) 215–225.",
 "M.B. Ferraro, P. Giordani, A toolbox for fuzzy clustering using the R programming language, Fuzzy Sets Syst. 279 (2015) 1–16.",
 "R. Sibson, SLINK: an optimally efficient algorithm for the single-link cluster method, Comput. J. 16 (1) (1973) 30–34.",
]
for i, r in enumerate(REFS, 1):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(2)
    add_runs(p, f"[{i}]\t{r}", size=9.5)
