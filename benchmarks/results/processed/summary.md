# RepoReady-Bench Processed Metrics (v1.1)

- **Selected canonical records**: `106` (from `166` total raw rows)
- **Accounted paid tokens (all raw runs)**: `1842928` (unknown usage runs: `0`)

## Experiment 2: Independent Verifier Reliability

| Group | Kind | N | TP | FP (False READY) | TN | FN | Bin Acc | Multi | Med (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `runtime` | 11 | 1 | 6 | 4 | 0 | 45.5% | 5/11 | 0.555 |
| `baseline` | `guard` | 1 | 0 | 1 | 0 | 0 | 0.0% | 0/1 | 0.000 |
| `verifier` | `runtime` | 11 | 1 | 0 | 10 | 0 | 100.0% | 11/11 | 2.713 |
| `verifier` | `guard` | 1 | 0 | 0 | 1 | 0 | 100.0% | 1/1 | 0.000 |

## Experiment 1: Environment Build & Recovery

| Exp | Group | N | Infra | Init | R | P | Run | RecOK | FRec | Stop | Med(s) | Tok |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|---:|
| `exp1_control` | `agent` | 3 | 0 | 0/3 | 0 | 0 | 0/3 | 0/3 | 0 | - | 21.8 | 211807 |
| `exp1_control` | `agent_rag` | 3 | 0 | 0/3 | 0 | 0 | 0/3 | 0/3 | 0 | - | 24.5 | 197803 |
| `exp1_control` | `rule_based` | 3 | 0 | 0/3 | 0 | 0 | 0/3 | 0/3 | 0 | - | 0.0 | 0 |
| `exp1_envbench` | `agent` | 10 | 2 | 2/10 | 0 | 1 | 1/10 | 0/6 | 0 | - | 14.9 | 252734 |
| `exp1_envbench` | `agent_rag` | 10 | 2 | 2/10 | 0 | 1 | 1/10 | 0/6 | 0 | - | 10.7 | 218096 |
| `exp1_envbench` | `rule_based` | 10 | 1 | 2/10 | 0 | 1 | 1/10 | 0/7 | 0 | - | 0.0 | 0 |
| `exp1_fixtures` | `agent` | 10 | 0 | 0/10 | 4 | 0 | 4/10 | 4/8 | 0 | 2/2 | 26.7 | 230605 |
| `exp1_fixtures` | `agent_rag` | 10 | 0 | 0/10 | 4 | 0 | 4/10 | 4/8 | 0 | 1/2 | 28.6 | 261425 |
| `exp1_fixtures` | `rule_based` | 10 | 0 | 0/10 | 4 | 0 | 4/10 | 4/8 | 0 | 2/2 | 4.2 | 0 |

## Experiment 2 (Natural Part, Deduplicated by Commit + Image + VerificationConfig)

- Build/recovery-succeeded runs: **18**
- Unique candidate environments: **14**
- Downgraded or rejected by Independent Verifier (non-READY): **2**
- Strict False READY (with baseline pytest exit=0 evidence): **0**

