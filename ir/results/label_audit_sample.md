# Hand-judgement sample for SciFact label incompleteness

Run `dense_bge_large`. ANTHROPIC_API_KEY is set. A one-token probe to claude-sonnet-4-6 was rejected because the account credit balance is too low. OPENAI_API_KEY is not set. No abstract was judged.
These pairs have not been labelled by a model or by this script. The label-corrected nDCG is pending until each pair is marked supports, refutes, or neither.
A pair is relevant, under SciFact (Wadden et al., 2020), when the abstract contains a rationale that implies the claim is true or implies it is false. Topic overlap is not enough. https://arxiv.org/html/2004.14974v6
Sampling seed 42. One query per pair. The unlabelled abstract is the highest-ranked unlabelled abstract that sits above a labelled document.
Stratum counts in this file:
- first label at rank 1, score still below 1: 8
- first label at rank 11–100: 8
- first label at rank 2: 8
- first label at rank 3–10: 8
- first label outside the top 100: 8

## Pair 1

- Stratum: first label at rank 1, score still below 1.
- Query `343`. First labelled rank: 1. nDCG@10: 0.9197. Labelled documents on this query: 2.
- Claim: Diabetic patients with acute coronary syndrome experience increased short-term and long-term risk for bleeding events.
- Labelled abstract `5884524` title: Impact of diabetes on long-term prognosis in patients with unstable angina and non-Q-wave myocardial infarction: results of the OASIS (Organization to Assess Strategies for Ischemic Syndromes) Registry.
- Unlabelled abstract `23783727` title: Ticagrelor vs. clopidogrel in patients with acute coronary syndromes and diabetes: a substudy from the PLATelet inhibition and patient Outcomes (PLATO) trial
- Unlabelled abstract, first two sentences: AIMS patients with diabetes mellitus (DM) have high platelet reactivity and are at increased risk of ischaemic events and bleeding post-acute coronary syndromes (ACS). In the PLATelet inhibition and patient Outcomes (PLATO) trial, ticagrelor reduced the primary composite endpoint of cardiovascular death, myocardial infarction, or stroke, but with similar rates of major bleeding compared with clopidogrel.
- Your label (supports / refutes / neither):

## Pair 2

- Stratum: first label at rank 1, score still below 1.
- Query `1274`. First labelled rank: 1. nDCG@10: 0.8385. Labelled documents on this query: 3.
- Claim: The tip of the inner tube of the toxic type VI secretion system (T6SS) antibacterial effector in Escherichia coli (E. coli) carries toxic effector proteins.
- Labelled abstract `27731651` title: A view to a kill: the bacterial type VI secretion system.
- Unlabelled abstract `22632303` title: Identification of T6SS-dependent effector and immunity proteins by Tn-seq in Vibrio cholerae.
- Unlabelled abstract, first two sentences: Type VI protein secretion system (T6SS) is important for bacterial competition through contact-dependent killing of competitors. T6SS delivers effectors to neighboring cells and corresponding antagonistic proteins confer immunity against effectors that are delivered by sister cells.
- Your label (supports / refutes / neither):

## Pair 3

- Stratum: first label at rank 1, score still below 1.
- Query `1379`. First labelled rank: 1. nDCG@10: 0.9709. Labelled documents on this query: 4.
- Claim: Women with a higher birth weight are more likely to develop breast cancer later in life.
- Labelled abstract `17450673` title: Intrauterine environments and breast cancer risk: meta-analysis and systematic review
- Unlabelled abstract `37480103` title: Pregnancy characteristics and maternal risk of breast cancer.
- Unlabelled abstract, first two sentences: CONTEXT During pregnancy, serum levels of estrogen, progesterone, and other hormones are markedly higher than during other periods of life. Pregnancy hormones primarily are produced in the placenta, and signs of placental impairment may serve as indirect markers of hormone exposures during pregnancy.
- Your label (supports / refutes / neither):

## Pair 4

- Stratum: first label at rank 1, score still below 1.
- Query `873`. First labelled rank: 1. nDCG@10: 0.7288. Labelled documents on this query: 5.
- Claim: Obesity is determined solely by environmental factors.
- Labelled abstract `29025270` title: An adoption study of human obesity.
- Unlabelled abstract `4345757` title: Obesity as a medical problem.
- Unlabelled abstract, first two sentences: Obesity is now so common within the world's population that it is beginning to replace undernutrition and infectious diseases as the most significant contributor to ill health. In particular, obesity is associated with diabetes mellitus, coronary heart disease, certain forms of cancer, and sleep-breathing disorders.
- Your label (supports / refutes / neither):

## Pair 5

- Stratum: first label at rank 1, score still below 1.
- Query `141`. First labelled rank: 1. nDCG@10: 0.8772. Labelled documents on this query: 2.
- Claim: Auditory entrainment is strengthened when people see congruent visual and auditory information.
- Labelled abstract `14437255` title: Congruent Visual Speech Enhances Cortical Entrainment to Continuous Auditory Speech in Noise-Free Conditions.
- Unlabelled abstract `10624000` title: Lip movements entrain the observers’ low-frequency brain oscillations to facilitate speech intelligibility
- Unlabelled abstract, first two sentences: During continuous speech, lip movements provide visual temporal signals that facilitate speech processing. Here, using MEG we directly investigated how these visual signals interact with rhythmic brain activity in participants listening to and seeing the speaker.
- Your label (supports / refutes / neither):

## Pair 6

- Stratum: first label at rank 1, score still below 1.
- Query `597`. First labelled rank: 1. nDCG@10: 0.9675. Labelled documents on this query: 3.
- Claim: Incidence rates of cervical cancer have decreased.
- Labelled abstract `36355784` title: The effect of mass screening on incidence and mortality of squamous and adenocarcinoma of cervix uteri.
- Unlabelled abstract `32423829` title: A cluster randomized, controlled trial of breast and cervix cancer screening in Mumbai, India: methodology and interim results after three rounds of screening.
- Unlabelled abstract, first two sentences: Cervix and Breast cancers are the most common cancers among women worldwide and extract a large toll in developing countries. In May 1998, supported by a grant from the NCI (US), the Tata Memorial Hospital, Mumbai, India, started a cluster-randomized, controlled, screening-trial for cervix and breast cancer using trained primary health workers to provide health-education, visual-inspection of cervix (with 4% acetic acid-VIA) and clinical breast examination (CBE) in the screening arm, and only health education in the control arm.
- Your label (supports / refutes / neither):

## Pair 7

- Stratum: first label at rank 1, score still below 1.
- Query `728`. First labelled rank: 1. nDCG@10: 0.8316. Labelled documents on this query: 2.
- Claim: Ly6C hi monocytes have a lower inflammatory capacity than Ly6C lo monocytes.
- Labelled abstract `36444198` title: Subpopulations of mouse blood monocytes differ in maturation stage and inflammatory response.
- Unlabelled abstract `22621251` title: Ly6Chi monocytes direct alternatively activated profibrotic macrophage regulation of lung fibrosis.
- Unlabelled abstract, first two sentences: RATIONALE Idiopathic pulmonary fibrosis (IPF) is a devastating disease. Antiinflammatory therapies, including corticosteroids, are of no benefit.
- Your label (supports / refutes / neither):

## Pair 8

- Stratum: first label at rank 1, score still below 1.
- Query `540`. First labelled rank: 1. nDCG@10: 0.6131. Labelled documents on this query: 2.
- Claim: Hypothalamic glutamate neurotransmission is crucial to energy balance.
- Labelled abstract `11886686` title: Synaptic glutamate release by ventromedial hypothalamic neurons is part of the neurocircuitry that prevents hypoglycemia.
- Unlabelled abstract `45154987` title: Glutamate mediates the function of melanocortin receptor 4 on Sim1 neurons in body weight regulation.
- Unlabelled abstract, first two sentences: The melanocortin receptor 4 (MC4R) is a well-established mediator of body weight homeostasis. However, the neurotransmitter(s) that mediate MC4R function remain largely unknown; as a result, little is known about the second-order neurons of the MC4R neural pathway.
- Your label (supports / refutes / neither):

## Pair 9

- Stratum: first label at rank 11–100.
- Query `913`. First labelled rank: 29. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: PPAR-RXRs are inhibited by PPAR ligands.
- Labelled abstract `3203590` title: Unique response pathways are established by allosteric interactions among nuclear hormone receptors
- Unlabelled abstract `56486733` title: Peroxisome Proliferator Activated Receptor gamma (PPARγ) Agonist Rosiglitazone Ameliorate Airway Inflammation by Inhibiting Toll-Like Receptor 2 (TLR2)/Nod-Like Receptor with Pyrin Domain Containing 3 (NLRP3) Inflammatory Corpuscle Activation in Asthmatic Mice
- Unlabelled abstract, first two sentences: BACKGROUND The purpose of this study was to explore the function and mechanism of peroxisome proliferator activated receptor agonist (PPARγ) in the toll-like receptor 2 (TLR2)/nod-like receptor with pyrin domain containing 3 (NLRP3) inflammatory corpuscle pathway of asthmatic mice. MATERIAL AND METHODS Eighteen female mice (C57) were randomly divided into 4 groups: the control group, the asthma model group challenged by ovalbumin (OVA), the rosiglitazone group, and the PPARγ agonist rosiglitazone treatment group.
- Your label (supports / refutes / neither):

## Pair 10

- Stratum: first label at rank 11–100.
- Query `1200`. First labelled rank: 25. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: The binding orientation of the ML-SA1 activator at hTRPML2 is different from the binding orientation of the ML-SA1 activator at hTRPML1.
- Labelled abstract `3441524` title: Human TRPML1 channel structures in open and closed conformations
- Unlabelled abstract `21114100` title: A small molecule restores function to TRPML1 mutant isoforms responsible for mucolipidosis type IV.
- Unlabelled abstract, first two sentences: Mucolipidosis type IV (MLIV) is an autosomal recessive lysosomal storage disorder often characterized by severe neurodevelopmental abnormalities and neuro-retinal degeneration. Mutations in the TRPML1 gene are causative for MLIV.
- Your label (supports / refutes / neither):

## Pair 11

- Stratum: first label at rank 11–100.
- Query `554`. First labelled rank: 11. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Immune complex triggered cell death leads to extracellular release of neutrophil protein HMGB1.
- Labelled abstract `1049501` title: Neutrophil extracellular traps enriched in oxidized mitochondrial DNA are interferogenic and contribute to lupus-like disease
- Unlabelled abstract `9225850` title: Non-canonical PI3K-Cdc42-Pak-Mek-Erk Signaling Promotes Immune-Complex-Induced Apoptosis in Human Neutrophils
- Unlabelled abstract, first two sentences: Neutrophils are peripheral blood leukocytes that represent the first line of immune cell defense against bacterial and fungal infections but are also crucial players in the generation of the inflammatory response. Many neutrophil cell surface receptors regulate important cellular processes via activation of agonist-activated PI3Ks.
- Your label (supports / refutes / neither):

## Pair 12

- Stratum: first label at rank 11–100.
- Query `1191`. First labelled rank: 32. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: The amount of publicly available DNA data doubles every 10 years.
- Labelled abstract `30655442` title: The EMBL nucleotide sequence database.
- Unlabelled abstract `37641175` title: Metabolic DNA as the origin of spontaneously released DNA?
- Unlabelled abstract, first two sentences: A DNA fraction is spontaneously released from living, but not dead or dying, human, other mammalian, avian, amphibian, plant, and prokaryote cells. The spontaneously released DNA fraction has been shown to be (a) present in both actively dividing and nondividing, differentiated cell populations; (b) labile; (c) associated with DNA-dependent RNA or DNA polymerase; (d) associated with an RNA fraction; and to have (e) a lower molecular weight than the typical genetic DNA fraction; and (f) Alu repeat sequences in increased proportions compared to a unique gene in plasma/serum.
- Your label (supports / refutes / neither):

## Pair 13

- Stratum: first label at rank 11–100.
- Query `238`. First labelled rank: 48. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Cells undergoing methionine restriction may activate miRNAs.
- Labelled abstract `2251426` title: microRNAs: A Safeguard against Turmoil?
- Unlabelled abstract `2000038` title: MicroRNAs can generate thresholds in target gene expression
- Unlabelled abstract, first two sentences: MicroRNAs (miRNAs) are short, highly conserved noncoding RNA molecules that repress gene expression in a sequence-dependent manner. We performed single-cell measurements using quantitative fluorescence microscopy and flow cytometry to monitor a target gene's protein expression in the presence and absence of regulation by miRNA.
- Your label (supports / refutes / neither):

## Pair 14

- Stratum: first label at rank 11–100.
- Query `508`. First labelled rank: 11. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Hematopoietic Stem Cell purification reaches purity rate of up to 50%.
- Labelled abstract `13980338` title: Combined Single-Cell Functional and Gene Expression Analysis Resolves Heterogeneity within Stem Cell Populations
- Unlabelled abstract `25516011` title: Purification and characterization of mouse hematopoietic stem cells.
- Unlabelled abstract, first two sentences: Mouse bone marrow hematopoietic stem cells were isolated with the use of a variety of phenotypic markers. These cells can proliferate and differentiate with approximately unit efficiency into myelomonocytic cells, B cells, or T cells.
- Your label (supports / refutes / neither):

## Pair 15

- Stratum: first label at rank 11–100.
- Query `659`. First labelled rank: 17. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Ivermectin is used to treat lymphatic filariasis.
- Labelled abstract `1215116` title: “Rapid-Impact Interventions”: How a Policy of Integrated Control for Africa's Neglected Tropical Diseases Could Benefit the Poor
- Unlabelled abstract `27264454` title: Imiquimod 5% cream for the treatment of superficial basal cell carcinoma: results from a randomized vehicle-controlled phase III study in Europe.
- Unlabelled abstract, first two sentences: BACKGROUND Imiquimod is an immune response modifier that acts through toll-like receptor 7 to induce cytokine production and a subsequent innate and adaptive cell-mediated immune response. Clinical studies have demonstrated clinical and histological clearance of superficial basal cell carcinoma (sBCC) after treatment with imiquimod 5% cream.
- Your label (supports / refutes / neither):

## Pair 16

- Stratum: first label at rank 11–100.
- Query `887`. First labelled rank: 15. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Only a minority of cells survive development after differentiation into stress-resistant spores.
- Labelled abstract `18855191` title: Exploitative and Hierarchical Antagonism in a Cooperative Bacterium
- Unlabelled abstract `22908536` title: Stress and host immunity amplify Mycobacterium tuberculosis phenotypic heterogeneity and induce nongrowing metabolically active forms.
- Unlabelled abstract, first two sentences: Nonreplicating and metabolically quiescent bacteria are implicated in latent tuberculosis infections and relapses following "sterilizing" chemotherapy. However, evidence linking bacterial dormancy and persistence in vivo is largely inconclusive.
- Your label (supports / refutes / neither):

## Pair 17

- Stratum: first label at rank 2.
- Query `327`. First labelled rank: 2. nDCG@10: 0.6309. Labelled documents on this query: 1.
- Claim: Deletion of αvβ8 does not result in a spontaneous inflammatory phenotype.
- Labelled abstract `17997584` title: Integrin αvβ8-Mediated TGF-β Activation by Effector Regulatory T Cells Is Essential for Suppression of T-Cell-Mediated Inflammation
- Unlabelled abstract `23912923` title: Disruption of the immune-checkpoint VISTA gene imparts a proinflammatory phenotype with predisposition to the development of autoimmunity.
- Unlabelled abstract, first two sentences: V domain-containing Ig suppressor of T-cell activation (VISTA) is a negative checkpoint regulator that suppresses T cell-mediated immune responses. Previous studies using a VISTA-neutralizing monoclonal antibody show that VISTA blockade enhances T-cell activation.
- Your label (supports / refutes / neither):

## Pair 18

- Stratum: first label at rank 2.
- Query `133`. First labelled rank: 2. nDCG@10: 0.7589. Labelled documents on this query: 5.
- Claim: Assembly of invadopodia is triggered by focal generation of phosphatidylinositol-3,4-biphosphate and the activation of the nonreceptor tyrosine kinase Src.
- Labelled abstract `16280642` title: Sequential signals toward podosome formation in NIH-src cells
- Unlabelled abstract `86694016` title: Molecular mechanisms of invadopodium formation: the role of the N-WASP–Arp2/3 complex pathway and cofilin
- Unlabelled abstract, first two sentences: Invadopodia are actin-rich membrane protrusions with a matrix degradation activity formed by invasive cancer cells. We have studied the molecular mechanisms of invadopodium formation in metastatic carcinoma cells.
- Your label (supports / refutes / neither):

## Pair 19

- Stratum: first label at rank 2.
- Query `385`. First labelled rank: 2. nDCG@10: 0.6934. Labelled documents on this query: 2.
- Claim: Epigenetic modulating agents (EMAs) modulate antitumor immune response in a cancer model system.
- Labelled abstract `9955779` title: Epigenetic Therapy Ties MYC Depletion to Reversing Immune Evasion and Treating Lung Cancer
- Unlabelled abstract `1032372` title: Augmenting Antitumor Immune Responses with Epigenetic Modifying Agents
- Unlabelled abstract, first two sentences: Epigenetic silencing of immune-related genes is a striking feature of the cancer genome that occurs in the process of tumorigenesis. This phenomena impacts antigen processing and antigen presentation by tumor cells and facilitates evasion of immunosurveillance.
- Your label (supports / refutes / neither):

## Pair 20

- Stratum: first label at rank 2.
- Query `513`. First labelled rank: 2. nDCG@10: 0.6309. Labelled documents on this query: 1.
- Claim: High cardiopulmonary fitness causes increased mortality rate.
- Labelled abstract `13230773` title: Prevalence and cardiovascular disease correlates of low cardiorespiratory fitness in adolescents and adults.
- Unlabelled abstract `12770738` title: Cardiorespiratory fitness and body mass index as predictors of cardiovascular disease mortality among men with diabetes.
- Unlabelled abstract, first two sentences: BACKGROUND Questions remain as to whether higher levels of cardiorespiratory fitness, a measure of regular physical activity, are associated with lower risk of cardiovascular disease (CVD) mortality in overweight and obese individuals with diabetes. Our objective was to quantify the independent and joint relations of cardiorespiratory fitness (hereafter, fitness) and body mass index (BMI; calculated as weight in kilograms divided by the square of height in meters) with CVD mortality in men with diabetes.
- Your label (supports / refutes / neither):

## Pair 21

- Stratum: first label at rank 2.
- Query `527`. First labelled rank: 2. nDCG@10: 0.6309. Labelled documents on this query: 1.
- Claim: Homozygous deletion of murine Sbds gene from osterix-expressing mesenchymal stem and progenitor cells (MPCs) prevents oxidative stress.
- Labelled abstract `3863543` title: Mesenchymal Inflammation Drives Genotoxic Stress in Hematopoietic Stem Cells and Predicts Disease Evolution in Human Pre-leukemia.
- Unlabelled abstract `5765455` title: Reactive oxygen species, DNA damage, and error-prone repair: a model for genomic instability with progression in myeloid leukemia?
- Unlabelled abstract, first two sentences: Myelodysplastic syndromes (MDS) comprise a heterogeneous group of disorders characterized by ineffective hematopoiesis, with an increased propensity to develop acute myelogenous leukemia (AML). The molecular basis for MDS progression is unknown, but a key element in MDS disease progression is loss of chromosomal material (genomic instability).
- Your label (supports / refutes / neither):

## Pair 22

- Stratum: first label at rank 2.
- Query `691`. First labelled rank: 2. nDCG@10: 0.6309. Labelled documents on this query: 1.
- Claim: Leukemia associated Rho guanine nucleotide-exchange factor represses RhoA in response to SRC activation.
- Labelled abstract `10991183` title: The Rho GEFs LARG and GEF-H1 regulate the mechanical response to force on integrins
- Unlabelled abstract `33076846` title: Role of RhoA-specific guanine exchange factors in regulation of endomitosis in megakaryocytes.
- Unlabelled abstract, first two sentences: Polyploidization can precede the development of aneuploidy in cancer. Polyploidization in megakaryocytes (Mks), in contrast, is a highly controlled developmental process critical for efficient platelet production via unknown mechanisms.
- Your label (supports / refutes / neither):

## Pair 23

- Stratum: first label at rank 2.
- Query `1278`. First labelled rank: 2. nDCG@10: 0.6309. Labelled documents on this query: 1.
- Claim: The treatment of cancer patients with co-IR blockade does not cause any adverse autoimmune events.
- Labelled abstract `11335781` title: Is autoimmunity the Achilles' heel of cancer immunotherapy?
- Unlabelled abstract `22635278` title: Immunotherapy of metastatic kidney cancer.
- Unlabelled abstract, first two sentences: From April 1986 to September 2000, 122 MRCC patients were treated by monthly intralymphatic injections (containing a mean of 573 IL-2 U and 26 x 10(6) LAK cells) and i.m. administration of IFN and TF; 71 patients also received a 3-day cycle of monthly IL-2 inhalations with a mean of 998 daily U.
- Your label (supports / refutes / neither):

## Pair 24

- Stratum: first label at rank 2.
- Query `415`. First labelled rank: 2. nDCG@10: 0.6309. Labelled documents on this query: 1.
- Claim: Female carriers of the Apolipoprotein E4 (APOE4) allele have increased risk for dementia.
- Labelled abstract `6309659` title: Reproductive period and risk of dementia in postmenopausal women.
- Unlabelled abstract `51386222` title: Effects of Age, Sex, and Ethnicity on the Association Between Apolipoprotein E Genotype and Alzheimer Disease: A Meta-analysis
- Unlabelled abstract, first two sentences: Objective. To examine more closely the association between apolipoprotein E (APOE) genotype and Alzheimer disease (AD) by age and sex in populations of various ethnic and racial denominations.
- Your label (supports / refutes / neither):

## Pair 25

- Stratum: first label at rank 3–10.
- Query `303`. First labelled rank: 3. nDCG@10: 0.5000. Labelled documents on this query: 1.
- Claim: DMRT1 is a sex-determining gene that is epigenetically regulated by the MHM region.
- Labelled abstract `4388470` title: Somatic sex identity is cell-autonomous in the chicken
- Unlabelled abstract `4085204` title: Transcripts of the MHM region on the chicken Z chromosome accumulate as non-coding RNA in the nucleus of female cells adjacent to the DMRT1 locus
- Unlabelled abstract, first two sentences: The male hypermethylated (MHM) region, located near the middle of the short arm of the Z chromosome of chickens, consists of approximately 210 tandem repeats of a BamHI 2.2-kb sequence unit. Cytosines of the CpG dinucleotides of this region are extensively methylated on the two Z chromosomes in the male but much less methylated on the single Z chromosome in the female.
- Your label (supports / refutes / neither):

## Pair 26

- Stratum: first label at rank 3–10.
- Query `1281`. First labelled rank: 8. nDCG@10: 0.3155. Labelled documents on this query: 1.
- Claim: The ureABIEFGH gene cluster is induced by nickel (II) ion.
- Labelled abstract `4387784` title: Structure of the proton-gated urea channel from the gastric pathogen Helicobacter pylori
- Unlabelled abstract `29214508` title: Klebsiella aerogenes urease gene cluster: sequence of ureD and demonstration that four accessory genes (ureD, ureE, ureF, and ureG) are involved in nickel metallocenter biosynthesis.
- Unlabelled abstract, first two sentences: The region located immediately upstream from the Klebsiella aerogenes urease structural genes was sequenced and shown to possess an open reading frame capable of encoding a 29.8-kDa peptide. Deletions were generated in this gene, denoted ureD, and in each of the genes (ureE, ureF, and ureG) located immediately downstream of the three structural genes.
- Your label (supports / refutes / neither):

## Pair 27

- Stratum: first label at rank 3–10.
- Query `1049`. First labelled rank: 3. nDCG@10: 0.5000. Labelled documents on this query: 1.
- Claim: Ribosomopathies have a low degree of cell and tissue specific pathology.
- Labelled abstract `12486491` title: Ribosome-Mediated Specificity in Hox mRNA Translation and Vertebrate Tissue Patterning
- Unlabelled abstract `8925851` title: Review article
- Unlabelled abstract, first two sentences: Ribosomopathies compose a collection of disorders in which genetic abnormalities cause impaired ribosome biogenesis and function, resulting in specific clinical phenotypes. Congenital mutations in RPS19 and other genes encoding ribosomal proteins cause Diamond-Blackfan anemia, a disorder characterized by hypoplastic, macrocytic anemia.
- Your label (supports / refutes / neither):

## Pair 28

- Stratum: first label at rank 3–10.
- Query `870`. First labelled rank: 4. nDCG@10: 0.4307. Labelled documents on this query: 1.
- Claim: Obesity decreases life quality.
- Labelled abstract `195689316` title: Body-mass index and cause-specific mortality in 900 000 adults: collaborative analyses of 57 prospective studies.
- Unlabelled abstract `43220289` title: Psychological Outcome 4 Years after Restrictive Bariatric Surgery
- Unlabelled abstract, first two sentences: Extreme obesity is associated with severe psychiatric and somatic comorbidity and impairment of psychosocial functioning. Bariatric surgery is the most effective treatment not only with regard to weight loss but also with obesity-associated illnesses.
- Your label (supports / refutes / neither):

## Pair 29

- Stratum: first label at rank 3–10.
- Query `619`. First labelled rank: 4. nDCG@10: 0.4825. Labelled documents on this query: 2.
- Claim: Increased vessel density along with a reduction in fibrosis decreases the efficacy of chemotherapy treatments.
- Labelled abstract `20888849` title: Inhibition of Hedgehog signaling enhances delivery of chemotherapy in a mouse model of pancreatic cancer.
- Unlabelled abstract `1171121` title: Microvessel Density and Status of p53 Protein as Potential Prognostic Factors for Adjuvant Anthracycline Chemotherapy in Retrospective Analysis of Early Breast Cancer Patients Group
- Unlabelled abstract, first two sentences: A considerable subgroup of patients with early breast cancer does not address benefits of anthracycline based chemotherapy. The aim of this retrospective study was to investigate the effect of microvessel density (MVD) and status of p53 protein on 5-year disease free survival (DFS) in the group of breast cancer patients treated with anthracyclines in adjuvant setting.
- Your label (supports / refutes / neither):

## Pair 30

- Stratum: first label at rank 3–10.
- Query `3`. First labelled rank: 4. nDCG@10: 0.4307. Labelled documents on this query: 1.
- Claim: 1,000 genomes project enables mapping of genetic sequence variation consisting of rare variants with larger penetrance effects than common variants.
- Labelled abstract `14717500` title: Rare Variants Create Synthetic Genome-Wide Associations
- Unlabelled abstract `2739854` title: Rare and common variants: twenty arguments
- Unlabelled abstract, first two sentences: Genome-wide association studies have greatly improved our understanding of the genetic basis of disease risk. The fact that they tend not to identify more than a fraction of the specific causal loci has led to divergence of opinion over whether most of the variance is hidden as numerous rare variants of large effect or as common variants of very small effect.
- Your label (supports / refutes / neither):

## Pair 31

- Stratum: first label at rank 3–10.
- Query `674`. First labelled rank: 8. nDCG@10: 0.3155. Labelled documents on this query: 1.
- Claim: LDL cholesterol has no involvement in the development of cardiovascular disease.
- Labelled abstract `2095573` title: LDL-cholesterol concentrations: a genome-wide association study
- Unlabelled abstract `9814332` title: LDL inhibits the mediation of cholesterol efflux from macrophage foam cells by apoA-I-containing lipoproteins. A putative mechanism for foam cell formation.
- Unlabelled abstract, first two sentences: Although the accumulation of cholesterol in macrophages appears to be an initial step in atherogenesis, low-density lipoprotein (LDL), a major risk factor for atherosclerosis, does not promote cholesterol accumulation in macrophages in its native form. On the other hand, apolipoprotein (apo) A-I-containing lipoprotein removes cholesterol from cholesterol-loaded macrophages (foam cells) and prevents cholesterol from accumulating in the cells.
- Your label (supports / refutes / neither):

## Pair 32

- Stratum: first label at rank 3–10.
- Query `268`. First labelled rank: 7. nDCG@10: 0.3333. Labelled documents on this query: 1.
- Claim: Cold exposure increases BAT recruitment.
- Labelled abstract `970012` title: Cold Exposure Promotes Atherosclerotic Plaque Growth and Instability via UCP1-Dependent Lipolysis
- Unlabelled abstract `25308734` title: A dynamic population model to investigate effects of climate on geographic range and seasonality of the tick Ixodes scapularis.
- Unlabelled abstract, first two sentences: A dynamic population model of Ixodes scapularis, the vector of a number of tick-borne zoonoses in North America, was developed to simulate effects of temperature on tick survival and seasonality. Tick development rates were modelled as temperature-dependent time delays, calculated using mean monthly normal temperature data from specific meteorological stations.
- Your label (supports / refutes / neither):

## Pair 33

- Stratum: first label outside the top 100.
- Query `1110`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Suboptimal nutrition is not predictive of chronic disease
- Labelled abstract `13770184` title: Global, regional, and national comparative risk assessment of 79 behavioural, environmental and occupational, and metabolic risks or clusters of risks, 1990–2015: a systematic analysis for the Global Burden of Disease Study 2015
- Unlabelled abstract `41310252` title: Dietary fat and obesity: evidence from epidemiology.
- Unlabelled abstract, first two sentences: The epidemiological evidence that a high-fat diet promotes the development of obesity is considered suggestive but not definitive. The purpose of this paper is to provide a review of various epidemiological methods that have been used to address this issue as well as an updated summary of the existing evidence.
- Your label (supports / refutes / neither):

## Pair 34

- Stratum: first label outside the top 100.
- Query `502`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Healthcare delivery efficiency in crowded delivery centers is impaired by improving structural, logistical, and interpersonal elements.
- Labelled abstract `13071728` title: The HIV Treatment Gap: Estimates of the Financial Resources Needed versus Available for Scale-Up of Antiretroviral Therapy in 97 Countries from 2015 to 2020
- Unlabelled abstract `13906581` title: Patient Outcomes with Teaching Versus Nonteaching Healthcare: A Systematic Review
- Unlabelled abstract, first two sentences: Background  Extensive debate exists in the healthcare community over whether outcomes of medical care at teaching hospitals and other healthcare units are better or worse than those at the respective nonteaching ones. Thus, our goal was to systematically evaluate the evidence pertaining to this question.
- Your label (supports / refutes / neither):

## Pair 35

- Stratum: first label outside the top 100.
- Query `716`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Low expression of miR7a exerts a biological function in testis.
- Labelled abstract `18421962` title: Assessing the ceRNA hypothesis with quantitative measurements of miRNA and target abundance.
- Unlabelled abstract `13290521` title: MicroRNA-7: A miRNA with expanding roles in development and disease.
- Unlabelled abstract, first two sentences: MicroRNAs (miRNAs) are a family of short, non-coding RNA molecules (∼22nt) involved in post-transcriptional control of gene expression. They act via base-pairing with mRNA transcripts that harbour target sequences, resulting in accelerated mRNA decay and/or translational attenuation.
- Your label (supports / refutes / neither):

## Pair 36

- Stratum: first label outside the top 100.
- Query `1213`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: The deregulated and prolonged activation of monocytes has deleterious effects in inflammatory diseases.
- Labelled abstract `14407673` title: Myeloid-specific Krüppel-like factor 2 inactivation increases macrophage and neutrophil adhesion and promotes atherosclerosis.
- Unlabelled abstract `21498497` title: TLR activation triggers the rapid differentiation of monocytes into macrophages and dendritic cells
- Unlabelled abstract, first two sentences: Leprosy enables investigation of mechanisms by which the innate immune system contributes to host defense against infection, because in one form, the disease progresses, and in the other, the infection is limited. We report that Toll-like receptor (TLR) activation of human monocytes induces rapid differentiation into two distinct subsets: DC-SIGN+ CD16+ macrophages and CD1b+ DC-SIGN− dendritic cells.
- Your label (supports / refutes / neither):

## Pair 37

- Stratum: first label outside the top 100.
- Query `1363`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: Venules have a thinner or absent smooth layer compared to arterioles.
- Labelled abstract `8290953` title: Scaffold-based three-dimensional human fibroblast culture provides a structural matrix that supports angiogenesis in infarcted heart tissue.
- Unlabelled abstract `7711685` title: Lessons from sudden coronary death: a comprehensive morphological classification scheme for atherosclerotic lesions.
- Unlabelled abstract, first two sentences: This review will reconsider the current paradigm for understanding the critical, final steps in the progression of atherosclerotic lesions. That scheme, largely an outgrowth of observations of autopsy tissues by Davies and colleagues,1 2 asserts that the cause of death in atherosclerotic coronary artery disease is rupture of an advanced atherosclerotic lesion.
- Your label (supports / refutes / neither):

## Pair 38

- Stratum: first label outside the top 100.
- Query `1179`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: The PRR MDA5 has a central DExD/H RNA helices domain.
- Labelled abstract `31272411` title: Immune signaling by RIG-I-like receptors.
- Unlabelled abstract `20018321` title: Mitochondrial RNA Granules Are Centers for Posttranscriptional RNA Processing and Ribosome Biogenesis.
- Unlabelled abstract, first two sentences: Cytoplasmic RNA granules play a central role in mRNA metabolism, but the importance of mitochondrial RNA granules remains relatively unexplored. We characterized their proteome and found that they contain a large toolbox of proteins dedicated to RNA metabolism.
- Your label (supports / refutes / neither):

## Pair 39

- Stratum: first label outside the top 100.
- Query `1175`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: The PPR MDA5 has two N-terminal CARD domains.
- Labelled abstract `31272411` title: Immune signaling by RIG-I-like receptors.
- Unlabelled abstract `16280642` title: Sequential signals toward podosome formation in NIH-src cells
- Unlabelled abstract, first two sentences: Podosomes (also termed invadopodia in cancer cells) are actin-rich adhesion structures with matrix degradation activity that develop in various cell types. Despite their significant physiological importance, the molecular mechanism of podosome formation is largely unknown.
- Your label (supports / refutes / neither):

## Pair 40

- Stratum: first label outside the top 100.
- Query `834`. First labelled rank: outside the retrieved top 100. nDCG@10: 0.0000. Labelled documents on this query: 1.
- Claim: NOX2-independent pathways can generate peroxynitrite by reacting with nitrogen intermediates.
- Labelled abstract `5483793` title: Altered recognition of antigen is a mechanism of CD8+ T cell tolerance in cancer
- Unlabelled abstract `23100962` title: Nitric oxide synthase generates superoxide and nitric oxide in arginine-depleted cells leading to peroxynitrite-mediated cellular injury.
- Unlabelled abstract, first two sentences: Besides synthesizing nitric oxide (NO), purified neuronal NO synthase (nNOS) can produce superoxide (.O2-) at lower L-Arg concentrations. By using electron paramagnetic resonance spin-trapping techniques, we monitored NO and .O2- formation in nNOS-transfected human kidney 293 cells.
- Your label (supports / refutes / neither):
