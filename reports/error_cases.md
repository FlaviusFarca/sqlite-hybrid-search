# Error Analysis — BEIR SciFact (Test Split)

Generated from `reports/eval_results.json` (300 queries, 5183 documents).

## 1. Top 5 Worst Queries for `hybrid_rerank_25` (Lowest nDCG@10)

### 1. Query `1` (nDCG@10 = 0.0000, Recall@10 = 0.0000)
- **Query:** 0-dimensional biomaterials show inductive properties.
- **Relevant (qrels):** `31715818` — New opportunities: the use of nanotechnologies to manipulate and track stem cells.
- **Top-3 Predicted (`hybrid_rerank_25`):**
  1. `43385013` — Epithelial and mesenchymal subpopulations within normal basal breast cell lines exhibit distinct stem cell/progenitor properties.
  2. `27049238` — Large deformation of red blood cell ghosts in a simple shear flow.
  3. `31543713` — Data analysis methods for detection of differential protein expression in two-dimensional gel electrophoresis.

### 2. Query `1110` (nDCG@10 = 0.0000, Recall@10 = 0.0000)
- **Query:** Suboptimal nutrition is not predictive of chronic disease
- **Relevant (qrels):** `13770184` — Global, regional, and national comparative risk assessment of 79 behavioural, environmental and occupational, and metabolic risks or clusters of risks, 1990–2015: a systematic analysis for the Global Burden of Disease Study 2015
- **Top-3 Predicted (`hybrid_rerank_25`):**
  1. `18988265` — Susceptibility to exacerbation in chronic obstructive pulmonary disease.
  2. `22236223` — Renal Disease and Pregnancy
  3. `27408104` — Tailoring Nutritional Advice for Mexicans Based on Prevalence Profiles of Diet-Related Adaptive Gene Polymorphisms

### 3. Query `1175` (nDCG@10 = 0.0000, Recall@10 = 0.0000)
- **Query:** The PPR MDA5 has two N-terminal CARD domains.
- **Relevant (qrels):** `31272411` — Immune signaling by RIG-I-like receptors.
- **Top-3 Predicted (`hybrid_rerank_25`):**
  1. `56486733` — Peroxisome Proliferator Activated Receptor gamma (PPARγ) Agonist Rosiglitazone Ameliorate Airway Inflammation by Inhibiting Toll-Like Receptor 2 (TLR2)/Nod-Like Receptor with Pyrin Domain Containing 3 (NLRP3) Inflammatory Corpuscle Activation in Asthmatic Mice
  2. `22191759` — Purification and structural characterization of bovine cathelicidins, precursors of antimicrobial peptides.
  3. `15419873` — Cytosolic viral sensor RIG-I is a 5'-triphosphate-dependent translocase on double-stranded RNA.

### 4. Query `1179` (nDCG@10 = 0.0000, Recall@10 = 0.0000)
- **Query:** The PRR MDA5 has a central DExD/H RNA helices domain.
- **Relevant (qrels):** `31272411` — Immune signaling by RIG-I-like receptors.
- **Top-3 Predicted (`hybrid_rerank_25`):**
  1. `10627801` — Loss of DExD/H box RNA helicase LGP2 manifests disparate antiviral responses.
  2. `15419873` — Cytosolic viral sensor RIG-I is a 5'-triphosphate-dependent translocase on double-stranded RNA.
  3. `16058322` — MDA5 and PTPN2, two candidate genes for type 1 diabetes, modify pancreatic β-cell responses to the viral by-product double-stranded RNA

### 5. Query `1191` (nDCG@10 = 0.0000, Recall@10 = 0.0000)
- **Query:** The amount of publicly available DNA data doubles every 10 years.
- **Relevant (qrels):** `30655442` — The EMBL nucleotide sequence database.
- **Top-3 Predicted (`hybrid_rerank_25`):**
  1. `32421068` — Availability of evidence of benefits on overall survival and quality of life of cancer drugs approved by European Medicines Agency: retrospective cohort study of drug approvals 2009-13
  2. `11880289` — Effect of mammographic screening from age 40 years on breast cancer mortality in the UK Age trial at 17 years' follow-up: a randomised controlled trial.
  3. `36355784` — The effect of mass screening on incidence and mortality of squamous and adenocarcinoma of cervix uteri.

## 2. Top 3 Queries Where `lexical` Outperforms `dense` (Max `lexical - dense`)

### 1. Query `1363` (`lexical` = 1.0000, `dense` = 0.0000, delta = +1.0000)
- **Query:** Venules have a thinner or absent smooth layer compared to arterioles.
- **Relevant (qrels):** `8290953` — Scaffold-based three-dimensional human fibroblast culture provides a structural matrix that supports angiogenesis in infarcted heart tissue.
- **Top-3 Predicted (`lexical`):**
  1. `8290953` — Scaffold-based three-dimensional human fibroblast culture provides a structural matrix that supports angiogenesis in infarcted heart tissue.
  2. `1122279` — Endothelium-mediated relaxation of porcine collateral-dependent arterioles is improved by exercise training.
  3. `23513718` — Role of soluble guanylate cyclase in dilator responses of the cerebral microcirculation.
- **Top-3 Predicted (`dense`):**
  1. `25175997` — Pulmonary vascular lesions in end-stage idiopathic pulmonary fibrosis: Histopathologic study on lung explant specimens and correlations with pulmonary hemodynamics.
  2. `27049238` — Large deformation of red blood cell ghosts in a simple shear flow.
  3. `9310407` — The intravascular volume effect of Ringer's lactate is below 20%: a prospective study in humans

### 2. Query `198` (`lexical` = 1.0000, `dense` = 0.0000, delta = +1.0000)
- **Query:** CCL19 is absent within dLNs.
- **Relevant (qrels):** `2177022` — Immobilized chemokine fields and soluble chemokine gradients cooperatively shape migration patterns of dendritic cells.
- **Top-3 Predicted (`lexical`):**
  1. `2177022` — Immobilized chemokine fields and soluble chemokine gradients cooperatively shape migration patterns of dendritic cells.
  2. `40590358` — The sphingosine-1-phosphate receptor agonist FTY720 modulates dendritic cell trafficking in vivo.
  3. `13778710` — Chemokine-like receptor 1 (CMKLR1) and chemokine (C-C motif) receptor-like 2 (CCRL2); two multifunctional receptors with unusual properties.
- **Top-3 Predicted (`dense`):**
  1. `13231899` — In situ regulation of DC subsets and T cells mediates tumor regression in mice.
  2. `5132358` — Chimeric antigen receptor-modified T cells for acute lymphoid leukemia.
  3. `17934603` — CCR2 and CXCR4 regulate peripheral blood monocyte pharmacodynamics and link to efficacy in experimental autoimmune encephalomyelitis

### 3. Query `660` (`lexical` = 1.0000, `dense` = 0.0000, delta = +1.0000)
- **Query:** Ivermectin is used to treat onchocerciasis.
- **Relevant (qrels):** `1215116` — “Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor
- **Top-3 Predicted (`lexical`):**
  1. `1215116` — “Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor
  2. `2335873` — Arylsulfatase B Improves Locomotor Function after Mouse Spinal Cord Injury
  3. `3848469` — Epithelial to Mesenchymal Transition by TGFβ-1 Induction Increases Stemness Characteristics in Primary Non Small Cell Lung Cancer Cell Line
- **Top-3 Predicted (`dense`):**
  1. `7552215` — Long term pharmacotherapy for obesity and overweight: updated meta-analysis.
  2. `2522977` — Olmesartan-based therapies: an effective way to improve blood pressure control and cardiovascular protection.
  3. `21239672` — Use of macrolides in mother and child and risk of infantile hypertrophic pyloric stenosis: nationwide cohort study

## 3. Top 3 Queries Where `dense` Outperforms `lexical` (Max `dense - lexical`)

### 1. Query `1088` (`dense` = 1.0000, `lexical` = 0.0000, delta = +1.0000)
- **Query:** Silencing of Bcl2 is important for the maintenance and progression of tumors.
- **Relevant (qrels):** `37549932` — Antiapoptotic BCL-2 is required for maintenance of a model leukemia.
- **Top-3 Predicted (`dense`):**
  1. `37549932` — Antiapoptotic BCL-2 is required for maintenance of a model leukemia.
  2. `33638477` — BCL9 promotes tumor progression by conferring enhanced proliferative, metastatic, and angiogenic properties to cancer cells.
  3. `11900630` — Hematopoietic stem cells and other hematopoietic cells show broad resistance to chemotherapeutic agents in vivo when overexpressing bcl-2.
- **Top-3 Predicted (`lexical`):**
  1. `11915280` — Suppression of intestinal neoplasia by deletion of Dnmt3b
  2. `6923961` — Prostaglandin E2 promotes intestinal tumor growth via DNA methylation
  3. `41548287` — DNMT1 Inhibition Reprograms Pancreatic Cancer Stem Cells via Upregulation of the miR-17-92 Cluster.

### 2. Query `1278` (`dense` = 1.0000, `lexical` = 0.0000, delta = +1.0000)
- **Query:** The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events.
- **Relevant (qrels):** `11335781` — Is autoimmunity the Achilles' heel of cancer immunotherapy?
- **Top-3 Predicted (`dense`):**
  1. `11335781` — Is autoimmunity the Achilles' heel of cancer immunotherapy?
  2. `21009874` — Overall and cancer related mortality among patients with ocular inflammation treated with immunosuppressive drugs: retrospective cohort study.
  3. `52180874` — Efficacy of PD-1 or PD-L1 inhibitors and PD-L1 expression status in cancer: meta-analysis
- **Top-3 Predicted (`lexical`):**
  1. `2462673` — CD28 and ITK signals regulate autoreactive T cell trafficking
  2. `1454773` — In vitro characterization of the anti-PD-1 antibody nivolumab, BMS-936558, and in vivo toxicology in non-human primates.
  3. `11254040` — Adverse Events Associated With the Treatment of Multidrug-Resistant Tuberculosis: A Systematic Review and Meta-analysis.

### 3. Query `1279` (`dense` = 1.0000, `lexical` = 0.0000, delta = +1.0000)
- **Query:** The treatment of cancer patients with co-IR blockade precipitates adverse autoimmune events.
- **Relevant (qrels):** `11335781` — Is autoimmunity the Achilles' heel of cancer immunotherapy?
- **Top-3 Predicted (`dense`):**
  1. `11335781` — Is autoimmunity the Achilles' heel of cancer immunotherapy?
  2. `21009874` — Overall and cancer related mortality among patients with ocular inflammation treated with immunosuppressive drugs: retrospective cohort study.
  3. `25589047` — Treatment-related mortality with bevacizumab in cancer patients: a meta-analysis.
- **Top-3 Predicted (`lexical`):**
  1. `1454773` — In vitro characterization of the anti-PD-1 antibody nivolumab, BMS-936558, and in vivo toxicology in non-human primates.
  2. `37164306` — Knockdown of the co-chaperone Hop promotes extranuclear accumulation of Stat3 in mouse embryonic stem cells.
  3. `49432306` — Key questions about the checkpoint blockade-are microRNAs an answer?
