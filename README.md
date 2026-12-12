# TMT-Agentic-ACS

Research code for a temporal multimodal transformer and agent-based clinical-reasoning experiments for acute coronary syndrome risk assessment. This repository contains code and configuration only; it is not a clinical decision system.

## Data access and privacy

MIMIC-IV, MIMIC-IV-ED and MIMIC-IV-ECG data are NOT included. Each user must independently complete the required PhysioNet credentialing, training, data-use agreements and access approval, and obtain the datasets from PhysioNet. Follow each dataset's applicable access terms and data-use agreement. Do not commit raw or processed data, ECG waveforms, patient-level predictions, embeddings, clinician rating sheets, checkpoints, logs, secrets or outputs with patient or encounter identifiers. Aggregated results should only be shared after a separate disclosure and privacy review.

Data access information: [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/), [MIMIC-IV-ED](https://physionet.org/content/mimic-iv-ed/2.2/), and [MIMIC-IV-ECG](https://physionet.org/content/mimic-iv-ecg/). PhysioNet restricts sharing credentialed data with online services; do not send patient-level data to hosted LLMs or third-party APIs.

## Setup

The reference environment is Python 3.11; see environment.yml. Create an environment with conda env create -f environment.yml and activate acs-tmt. Accelerator-dependent training and local LLM inference need compatible CUDA/GPU hardware. Install the separate vLLM environment as described in README_AGENTS.md; review scripts before running them.

Set the project root and input locations in configs/default.yaml to your own secured storage. Default locations assume ~/vault/Sabzevari and the data/raw structure shown in that file. Keep restricted data outside the repository. Scripts also accept --set paths.root=/path/to/project (see script help).

## Workflow

- bash scripts/run_all.sh cpu builds the cohort and features; bash scripts/run_all.sh gpu trains and evaluates the TMT workflow. Inspect scripts/run_all.sh before running.
- bash scripts/run_agents.sh cpu, then bash scripts/run_agents.sh gpu, then a local LLM and bash scripts/run_agents.sh llm run the agent and reasoning layers. See README_AGENTS.md.
- bash scripts/run_extras.sh and bash scripts/run_extras2.sh provide additional analyses; consult their README files and assess the split and time implications first.
- Scripts produce sensitive intermediate files and checkpoints under the configured project root. Do not use the project root itself as a public checkout or publish those outputs. The export script's filters do not replace manual review.

## Interpretation and limitations

This is retrospective research and is not validated for clinical use. The original cohort selection includes troponin testing within three hours of arrival, which can create future-dependent selection at early prediction horizons. Lab feature availability uses storetime, but this alone does not remove selection bias. Some ECG and ED-departure timing assumptions also limit interpretation. Temporal split is not external-hospital validation. Previously observed test cohorts and post-hoc analyses must not be presented as untouched holdouts. The agent heads use embeddings from encoders trained on the same training split. Automated ECG measurements are approximate. Clinical knowledge-base entries retain draft status and require appropriate clinical review.

## Source and reproducibility

src/ contains the data-processing, TMT, agent and reasoning implementation; configs/ contains parameters; scripts/ contains workflow steps. The published code does not contain study data or pretrained weights. The exact results depend on dataset versions, preprocessing and the execution environment.

## Archived software version

Version v0.1.1 is archived on Zenodo: https://doi.org/10.5281/zenodo.25132123. The repository may change after this release; cite the archived version for reproducibility.
