# Rodic application context for Case Study 3

**Checked:** 3 December 2026  
**Purpose:** Explain the infrastructure and delivery fit of the assignment project. This note is context for a Rodic application; it is not a claim about the hiring assignment's scoring rubric.

## Public examples and limits

I did not find a verifiable publicly available accepted submission for this hiring assignment. The public Rodic material located is a separate programme: the Rodic InfraAI Innovation Challenge 2026, run with Nasscom and Startup India. Its roads, bridges, and tunnels theme concerns infrastructure applications, while its published criteria are for that challenge rather than this assignment. The page currently lists the final jury for 22 January 2027 and finale selection as TBA, so it does not provide an accepted sample to reproduce. [Rodic InfraAI Challenge](https://infrai.rodicconsultants.com/)

The official challenge criteria weight solution design (data sources, methodology, and technology) at 30%, innovation at 25%, problem identification at 20%, business impact at 15%, and responsible AI at 10%. These criteria are useful company context, not a substitute for the attached assignment instructions. [Published evaluation criteria](https://infrai.rodicconsultants.com/pdf/riaiic-evaluation-criteria.pdf)

## Case-study fit

This project screens recorded road-crash locations and ranks candidates using a Negative Binomial expected-count model and Empirical Bayes. It demonstrates a road-safety decision-support workflow relevant to infrastructure consulting. The current results use a Colorado extract; they do not establish performance on Indian roads or on a Rodic client network.

| Public challenge theme | Evidence in this project | What remains to validate |
|---|---|---|
| Problem identification | Defines intersection and road-stretch candidates, ranks the top 50, and reports later-year outcomes | Confirm the actual asset owner’s problem, network, and decision process |
| Solution design | Reproducible data pipeline, documented site grouping, Poisson/NB2 comparison, EB scoring, and out-of-time comparison | Add local AADT, stable asset IDs, full inventory, source lineage, and calibrated local models |
| Innovation | Connects spatial site construction, expected counts, frequency EB, and a separate severity-weighted screen | Frame novelty as the integrated workflow; do not claim a novel statistical method |
| Business impact | Proposes measuring coverage, field-confirmed top-k candidates, held-out calibration, and engineer review time | Baseline and targets require agreement with a road owner; no time savings or crash reductions were measured here |
| Responsible AI | Discloses the traffic-impact severity label, coverage gap, and source limitations; keeps ranking advisory | Use approved data access, explainable site cards, engineer sign-off, and post-treatment evaluation |

## Pilot proposal

The added presentation slide describes a proposed shadow-mode pilot on one Indian highway package. It requires an asset owner, local crash and injury records, AADT and vehicle mix, road geometry, stable junction or chainage identifiers, and approved access. Before the pilot starts, agree the baseline and thresholds for data coverage, field-confirmed candidates, held-out model performance, and engineer hours per shortlist. Human review remains required, and the Colorado ranking must not be transferred to the local network without calibration.

The proposal is deliberately framed as future work. This assignment did not measure implementation savings, safety outcomes, or field accuracy.
