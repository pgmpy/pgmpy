Wille, A., Zimmermann, P., Vranová, E., Fürholz, A., Laule, O., Bleuler, S., Hennig, L., Prelić, A., von Rohr, P.,
Thiele, L., Zitzler, E., Gruissem, W. and Bühlmann, P. (2004). Sparse graphical Gaussian modeling of the isoprenoid
gene network in Arabidopsis thaliana. Genome Biology, 5(11), R92.
DOI: https://doi.org/10.1186/gb-2004-5-11-r92

Sourced from Additional data file 1 of the paper (gb-2004-5-11-r92-s1.txt,
SHA256 d4ce7f64c1884e9f13af24b0929fca1d0ecbf602e5c4c3b161e08e9ac021e540):
https://link.springer.com/article/10.1186/gb-2004-5-11-r92#MOESM1
Also available from Europe PMC: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC545783/supplementaryFiles
Copyright © 2004 Wille et al.; licensee BioMed Central Ltd.
License: CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/), the license of the article and its additional files.

Data
----

Expression of 39 genes of the mevalonate (MVA) and non-mevalonate (MEP) isoprenoid pathways in 118 Affymetrix
ATH1 GeneChip microarrays. Each row is one microarray (experimental condition c1-c118 of the paper, in order) and each
column is one gene. The values are Affymetrix Microarray Suite 5.0 signals with each array scaled to a target value
of 1000 (Additional data file 3 of the paper). They are not log-transformed.

Table 1 of the paper lists 40 genes. The additional data file has 39 of them: GGPPS7 (At3g14550) is not in it.

Changes from the source file
----------------------------

- Transposed so that rows are microarrays and columns are genes. The condition labels c1-c118 are dropped.
- The annotation columns (pathway, EC number, AGI code, description, probe set) are dropped. The table below keeps
  the AGI code, pathway and probe set of each gene; the EC numbers and descriptions are in the source file.
- Columns are named by the gene names in Table 1 of the paper. Three names in the source file have extra suffixes:
  DXPS2(cla1) -> DXPS2, GGPPS1mt -> GGPPS1, PPDS2mt -> PPDS2.
- Tab-separated. The values are copied as text, without rounding.

data/arabidopsis-isoprenoid.continuous.txt
SHA256 98c46e6a05a2ea728707b1e4f9ee02985baa91b36d9194e05357e3b7665a191a

Experimental conditions (Additional data file 3)
------------------------------------------------

c1-c2      Wild-type and era mutant seedlings
c3-c5      Tissue culture, leaf and seedling (baseline)
c6-c14     Seedlings and adult leaves of wild-type and prenylation mutant plants
c15-c22    Wild-type and transgenic seedlings
c23-c30    Root inducible system with hormonal treatments
c31-c56    Light and dark time course in seedlings
c70-c92    Seedlings and adult leaves treated with lovastatin (MVA inhibitor) or fosmidomycin (MEP inhibitor)
c93-c118   Seedlings and leaves exposed to ozone

Additional data file 3 does not describe c57-c69.

Columns
-------

Pathway is the label in the source file.

Column    AGI        Pathway  Probe set
--------- ---------- -------- -----------
AACT1     AT5G47720  MVA      248779_at
AACT2     AT5G48230  MVA      248690_at
CMK       AT2G26930  MEP      266863_at
DPPS1     AT2G23410  MVA      267137_at
DPPS2     AT5G58770  MVA      247780_at
DPPS3     AT5G58780  MVA      247797_at
DXPS1     AT3G21500  MEP      258182_at
DXPS2     AT4G15560  MEP      245281_at
DXPS3     AT5G11380  MEP      250362_at
DXR       AT5G62790  MEP      247401_at
FPPS1     AT4G17190  MVA      245301_at
FPPS2     AT5G47770  MVA      248718_at
GGPPS1    AT1G49530  MVA      262391_at
GGPPS2    AT2G18620  MEP      265924_at
GGPPS3    AT2G18640  MVA      266068_at
GGPPS4    AT2G23800  MVA      267295_at
GGPPS5    AT3G14510  MVA      257274_at
GGPPS6    AT3G14530  MEP      258121_s_at
GGPPS8    AT3G20160  MVA      257117_at
GGPPS9    AT3G29430  MVA      256738_at
GGPPS10   AT3G32040  MEP      256684_at
GGPPS11   AT4G36810  MEP      246198_at
GGPPS12   AT4G38460  MEP      252996_s_at
GPPS      AT2G34630  MEP      266958_at
HDR       AT4G34350  MEP      253235_at
HDS       AT5G60600  MEP      247637_at
HMGR1     AT1G76490  MVA      259983_at
HMGR2     AT2G17370  MVA      264856_at
HMGS      AT4G11820  MVA      254845_at
IPPI1     AT3G02780  MEP      258619_at
IPPI2     AT5G16440  MVA      250117_at
MCT       AT2G02500  MEP      267220_at
MECPS     AT1G63970  MEP      260324_at
MK        AT5G27450  MVA      246778_at
MPDC1     AT2G38700  MVA      266414_at
MPDC2     AT3G54250  MVA      251881_at
PPDS1     AT1G17050  MEP      262526_at
PPDS2     AT1G78510  MEP      263122_at
UPPS1     AT2G17570  MVA      263075_at
