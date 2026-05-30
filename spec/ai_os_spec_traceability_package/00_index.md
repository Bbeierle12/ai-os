# Specification Index

## Current state

This package captures the first pass of the engineering-specification control system.

## Document groups

| Group | File | Purpose |
|---|---|---|
| Research | `research/question_inventory.md` | Atomic research questions and risk priorities. |
| Research | `research/answer_cards.md` | Compact answer cards with confidence and follow-ups. |
| Research | `research/evidence_index.md` | Evidence sources and how they support decisions. |
| Decisions | `decisions/*.md` | Architecture Decision Records. |
| Requirements | `requirements/system_requirements.md` | Numbered requirements grouped by domain. |
| Requirements | `requirements/traceability_matrix.csv` | Links requirements to decisions, tests, risks, and evidence. |
| Architecture | `architecture/engineering_spec_plan.md` | Plan for expanding the complete engineering spec. |
| Interfaces | `interfaces/interface_contracts.md` | Contract skeletons for major subsystem boundaries. |
| Verification | `verification/verification_plan.md` | Test levels and gates. |
| Security | `security/threat_model.md` | Assets, boundaries, attacks, mitigations. |
| CI/CD | `cicd/workflows_and_gates.md` | PR/main/nightly/release gates. |
| Release | `release/release_supply_chain_policy.md` | SBOM, provenance, signing, model manifests. |
| Ops | `operations/diagnostics_and_runbooks.md` | Stage markers, panic data, runbooks. |
| Governance | `governance/governance_policy.md` | ADR, review, security, and release process. |

## Specification maturity labels

- `DRAFT`: captured but not reviewed.
- `RESEARCHED`: supported by evidence from uploaded reports or external sources.
- `ACCEPTED`: ready to implement.
- `PROTOTYPE_REQUIRED`: needs a spike before final acceptance.
- `BLOCKED`: unresolved question or dependency.
