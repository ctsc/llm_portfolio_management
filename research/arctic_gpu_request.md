# ARCTIC GPU access: what we can run, what we need, how to ask

Prepared 2026-10-28 from Andalib Samandari's email and the four links in it, plus the
ARCTIC hardware page and the Georgia GTA prohibited-technology standard that the GSU
registry inherits from.

Sources:

- https://arcwiki.rs.gsu.edu/en/home/elpis/additional-allocation (request steps)
- https://arcwiki.rs.gsu.edu/policy/resource-allocations (SU definitions, tiers, document templates)
- https://arcwiki.rs.gsu.edu/en/home/acids/specifications (hardware)
- https://technology.gsu.edu/ai/policy-and-guidance/ (GSU AI policy)
- https://technology.gsu.edu/ai/tools/#tool-review-registry (approved and banned tools)
- https://gta-psg.georgia.gov/psg/concerned-goods-and-prohibited-vendors-and-services-ss-22-002 (state list, revised 2026-01-29)

---

## 1. Which open-source models are allowed

GSU does not publish an allow-list. Any model is permitted unless its developer appears on
a prohibition list. The registry FAQ says a prohibited tool may not be installed on
university systems, integrated via API, or used with university data. Running weights on
ARCTIC counts as installing on a university system.

### 1.1 GSU Tool Review Registry, model families

| Model family | Status | Note |
|---|---|---|
| DeepSeek | Prohibited | USG / State of Georgia policy |
| Qwen (Alibaba) | Prohibited | USG / State of Georgia policy |
| Claude (Anthropic) | OK with public data | Web use only, not university supported |
| ChatGPT (OpenAI) | OK with public data | Web use only, not university supported |
| Grok (xAI) | OK with public data | Web use only, not university supported |
| Copilot, Gemini, NotebookLM | Approved | Enterprise licensed |

### 1.2 Georgia GTA SS-22-002, AI-relevant entries

| Vendor | Effect on models |
|---|---|
| Alibaba products and services | Qwen banned |
| Baidu (Ernie, Wenku) | Ernie banned |
| Tencent | Hunyuan banned |
| DeepSeek | Banned |
| Lenovo, Huawei, ZTE, Hikvision, Dahua (hardware) | Not relevant to model choice |

### 1.3 Resulting model list

| Family | Allowed | Reason |
|---|---|---|
| Meta Llama | Yes | Not listed; ARCTIC already served Llama-3-8B-Instruct in their 2024 pilot |
| Microsoft Phi | Yes | Not listed |
| Google Gemma | Yes | Not listed |
| Mistral | Yes | Not listed |
| OpenAI gpt-oss | Yes | Not listed |
| IBM Granite, AI2 OLMo, NVIDIA Nemotron | Yes | Not listed |
| Qwen | No | Alibaba, explicitly prohibited |
| DeepSeek | No | Explicitly prohibited |
| Zhipu GLM, Moonshot Kimi, 01.AI Yi, MiniMax | Avoid | Not listed today, but same category the list keeps adding; a review could stall the request |

### 1.4 Impact on the study (decision D1)

Current D1 lists Qwen 3.5 4B as a primary local model. It must be removed, for ARCTIC and
for the desktop (GSU devices and data fall under the same policy).

| Role | Current | Proposed |
|---|---|---|
| Local primary 1 | Qwen 3.5 4B | Gemma 3 4B (`google/gemma-3-4b-it`) or promote Llama 3.2 3B |
| Local primary 2 | Phi-4 Mini 3.8B | Unchanged (`microsoft/Phi-4-mini-instruct`) |
| Local fallback | Llama 3.2 3B | Unchanged (`meta-llama/Llama-3.2-3B-Instruct`) |
| API | Claude Haiku 5.5, GPT-6 Luna | Unchanged (public data only, which matches the registry status) |

### 1.5 How ARCTIC serves models

Andalib's email says models are deployed "in LiteLLM". ARCTIC's 2024 slide deck shows a
Kubernetes LLM service with an OpenAI-compatible API and a Hugging Face Chat UI. So the
request names Hugging Face model IDs, ARCTIC loads them behind their LiteLLM gateway, and
our pipeline calls an OpenAI-compatible chat-completions endpoint with a base URL and key.
Ollama is probably not what they run; we need an OpenAI-compatible provider in
`llm/providers/`.

---

## 2. How ARCTIC measures compute

| Unit | Definition |
|---|---|
| GPU Service Unit (GPU SU) | One NVIDIA V100 32 GB for one hour. Other GPUs are "scaled according to their power" (factor for A100 not published; ask Andalib) |
| CPU SU | One CPU core for one hour. Memory is rounded up in 3 GB blocks, so 1 core + 5 GB for 1 hour = 2 SU |
| Memory SU | 1 GB reserved for one hour |
| Storage | Allocated in GB. 200 GB default, up to 2 TB free on request, $200/TB per 3 years beyond that |

### 2.1 Allocation tiers

| Tier | Compute cap | Review | Preemptible | Timing |
|---|---|---|---|---|
| Startup (SRCA) | 1,000 GPU SU, 10,000 CPU SU, 150 active jobs | None, granted automatically with PI status | Yes | Immediate |
| Research (ARCA) | Justified in proposal | Quarterly by Resource Allocation Committee | No | Submission window Oct 15 to Nov 1 (open now), notified Dec 15, starts Jan 1 |
| Paid (PA) | Billed monthly | None | No | Any time; V100 $0.40/hour, RTX $0.10/hour, Titan $0.14/hour, A2000 $0.20/hour |
| Condominium (CIRA) | Buy a node | None | No | $37K for a GPU node |

Startup allocations expire and cannot be renewed; PIs are expected to file an ARCA request
during the startup period if they want to continue.

### 2.2 Hardware (ACIDS)

| Node | Count | GPUs per node | GPU | Node RAM |
|---|---|---|---|---|
| PowerEdge C4140 | 8 | 4 | V100 | 384 GB |
| Supermicro | 1 | 6 | V100 | 512 GB |
| PowerEdge XE9680 | 2 | 8 | A100 | 1 TB |
| DGX A100 | 1 | 8 | A100 | 1 TB |
| R7425 (CPU side) | 8 | 1 | RTX 2080 | 256 GB |
| R7425 (CPU side) | 16 | 1 | A40 | 512 GB |
| R7425 (CPU side) | 2 | 1 | Titan V | 256 GB |

GPU partitions such as `qGPU24` cap a single job at 24 hours.

---

## 3. How much we need

### 3.1 Workload

| Quantity | Value | Source |
|---|---|---|
| Stocks per week | 100 | B4 |
| Prompt configurations | 3 (bare, skills, placebo) | B1 |
| Local models | 2 primary | D1 |
| Calls per model per week | 300 | 100 x 3 |
| Input tokens per call | ~8,000 | 6,000 skills cap (C4) + 1,500 news budget + instructions |
| Output tokens per call | 300 | `max_output_tokens` |
| Live weeks | ~20 plus pilot | January start to April deadline (A2, A3) |

### 3.2 Per model per week on one V100 (4B-class model, fp16, vLLM)

| Step | Tokens | Estimate |
|---|---|---|
| Prefill | 300 x 8k = 2.4M | ~10 min at a few thousand tok/s; prefix caching of the shared 6k skills prefix removes most of it |
| Decode | 300 x 300 = 90k | ~2 min |
| Model load, queueing, retries | | ~10 min |
| Wall time | | under 30 min, so under 1 GPU SU |
| Planning figure | | 3 GPU SU per model-week (3x margin) |

### 3.3 Total GPU SU for the study

| Item | GPU SU |
|---|---|
| 2 local models x 22 weeks x 3 SU | 132 |
| Pilot week, prompt test runs, benchmarking (Phase 17) | 50 |
| Kronos-base forecasts (100 stocks x 20 paths, 1 SU per week) | 25 |
| Reruns and fallback buffer | 100 |
| Total | ~300 |

Storage: a few GB of CSV per week; the default 200 GB is more than enough.

### 3.4 What this means

- 300 GPU SU is well under the 1,000 GPU SU startup cap. A PI startup allocation covers the
  whole study without an ARCA proposal.
- The ARCTIC policy itself says requests should be based on small-scale test runs, which
  is exactly what the startup tier is for.
- Startup jobs are preemptible. That interacts with the N1 failure rule (local job must
  finish by the weight-lock deadline). Mitigations: submit Friday night with a Monday
  pre-open deadline, keep the desktop GPU as the fallback executor, and if preemption
  becomes a problem, file an ARCA request in the next window or use a paid allocation
  (300 V100 hours at $0.40 = $120).
- A V100 is sufficient for 4B models in fp16. We do not need A100 nodes; asking for less
  speeds up approval and avoids the unknown A100 SU scaling factor.

---

## 4. What the PI's request must contain

Andalib asked that the request call out LiteLLM deployment specifically. Suggested content:

| Field | Value |
|---|---|
| Models (Hugging Face IDs) | `microsoft/Phi-4-mini-instruct`, `meta-llama/Llama-3.2-3B-Instruct`, `google/gemma-3-4b-it`; optionally `NeoQuasar/Kronos-base` + `NeoQuasar/Kronos-Tokenizer-base` (or run Kronos as a plain Slurm GPU job, it does not need LiteLLM) |
| Use case | Weekly batch scoring of ~300 single-stock prompts per model, temperature 0, no tools, deterministic JSON output. Public market data and public news only (no FERPA, HIPAA, or confidential university data), which avoids a data-classification review |
| Compute | One V100 per job, about 1 GPU-hour per model per week, about 300 GPU SU total |
| Duration | Pilot December 2026 to January 2027, live run through the April 2027 deadline |
| Storage | Under 10 GB; default 200 GB project space |
| Users | PI plus Carter |

### 4.1 Process (from the Elpis pages)

1. Only faculty/staff can hold PI status. The PI logs into https://elpis.rs.gsu.edu via CILogon and clicks Request PI Status; project specification "acids".
2. On approval the project gets the startup allocation (10,000 CPU hours, 1,000 GPU hours) automatically.
3. PI adds Carter as a project user.
4. If more than the startup allocation is needed, or to get non-preemptible access: open the project, click Request Resource Allocation, fill in the abstract, select users, attach the documents below.
5. Separately email Andalib with the LiteLLM model list, since that is a service deployment, not an SU count.

### 4.2 Required documents (for an ARCA request only)

| Document | Limit | Content |
|---|---|---|
| Main Document | 3 pages | Scientific background, objectives, justification of every resource requested |
| Code Performance and Scaling | 2 pages | Throughput numbers from section 3, test-run evidence |
| References | Optional | Bibliography |
| Progress Report, Publications, CVs | Not needed | Renewals and ECCS only |

Formatting: PDF only, 1-inch margins, Times New Roman 11 pt or Arial 10 pt, page numbers.
Over the page limit means returned without review.

---

## 5. Changes to make in this repo

1. `config/models.yaml`, `PLAN.md` section 0.3 (D1), `docs/open_questions.md`: remove
   `qwen3.5-4b`; add Gemma 3 4B or promote Llama 3.2 3B to primary; record the GSU/USG
   prohibition as the reason.
2. Add an OpenAI-compatible `litellm` provider in `src/portstudy/llm/providers/` (custom
   `base_url` and API key) so the same model entry can run on the desktop (Ollama) or on
   ARCTIC (LiteLLM).
3. `docs/runbook.md`: document the SU estimate, the Slurm submission, preemption risk, and
   the desktop fallback.
4. Open a question for Andalib: A100 to V100 SU scaling factor, and whether LiteLLM
   deployments run on the preemptible startup allocation.
