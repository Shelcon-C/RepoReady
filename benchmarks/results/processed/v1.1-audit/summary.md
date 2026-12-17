# RepoReady-Bench Processed Metrics (v1.1)

- **Selected canonical records**: `69` (from `80` total raw rows)
- **Accounted paid tokens (all raw runs)**: `1461826` (unknown usage runs: `0`)

## Experiment 1: Environment Build & Recovery

| Exp | Group | N | Infra | Init | R | P | Run | RecOK | FRec | Stop | Med(s) | Tok |
|---|---|---:|---:|---:|---:|---:|---|---|---:|---|---:|---:|
| `exp1_control` | `agent` | 3 | 0 | 0/3 | 0 | 0 | 0/3 | 0/3 | 0 | - | 21.8 | 211807 |
| `exp1_control` | `agent_rag` | 3 | 0 | 0/3 | 0 | 0 | 0/3 | 0/3 | 0 | - | 24.5 | 197803 |
| `exp1_control` | `rule_based` | 3 | 0 | 0/3 | 0 | 0 | 0/3 | 0/3 | 0 | - | 0.0 | 0 |
| `exp1_envbench` | `agent` | 10 | 2 | 2/10 | 0 | 1 | 1/10 | 0/6 | 0 | - | 14.9 | 252734 |
| `exp1_envbench` | `agent_rag` | 10 | 2 | 2/10 | 0 | 1 | 1/10 | 0/6 | 0 | - | 10.7 | 218096 |
| `exp1_envbench` | `rule_based` | 10 | 1 | 2/10 | 0 | 1 | 1/10 | 0/7 | 0 | - | 0.0 | 0 |
| `exp1_fixtures` | `agent` | 10 | 0 | 0/10 | 4 | 0 | 4/10 | 4/8 | 0 | 1/2 | 26.7 | 230605 |
| `exp1_fixtures` | `agent_rag` | 10 | 0 | 0/10 | 4 | 0 | 4/10 | 4/8 | 0 | 0/2 | 28.6 | 261425 |
| `exp1_fixtures` | `rule_based` | 10 | 0 | 0/10 | 4 | 0 | 4/10 | 4/8 | 0 | 2/2 | 4.2 | 0 |

## Experiment 2 (All candidates including fixtures, deduplicated)

- Build/recovery-succeeded runs: **18**
- Unique candidate environments: **14**
- Fixture candidates: 12
- Downgraded or rejected by Independent Verifier (non-READY): **2**
- Strict False READY **N/A**
