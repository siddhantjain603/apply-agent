# Architecture (v1, one agent)

Matches the code on the `m6-evaluation` branch.

```
goal + shelf ──► plan node ──► act node ──► plan ... ──► done | limit | needs_approval | failed
                  (1 model       (resolve names,
                   call)          run one tool)
                       every node writes its state to SQLite (RunStore)
```

## Pieces

| Piece | File | Job |
|---|---|---|
| Planner | `agent/planner.py` | One model call: pick a tool with arguments, or finish. Output is a JSON schema (`Decision`). Bad output is told back to the model and costs a step |
| Graph | `agent/graph.py` | LangGraph with two nodes. Holds the limits (15 steps, 60k token estimate), retries (2 s, 6 s), and the pause for approval |
| Shelf | `agent/workspace.py` | Named objects: `$resume`, `$job:id`, `$match:id`, `$draft:id`. The model names them. The code swaps in the real object. The prompt gets one-line summaries |
| Tools | `tools/*.py` | Plain functions: match, search, parse job, draft, grounding check, approval, Gmail draft, tracker |
| Registry | `tools/registry.py` | Checks arguments, runs the tool, returns a result that never raises, refuses approval tools without an approval for that exact content |
| Run store | `agent/runs.py` | SQLite. Resume after a crash. Approve later from a new process |
| Guard | `core/injection.py` | Copy of resume-guard's rules, applied to job text before any model sees it |
| Page | `frontend/` | Streams steps as they happen. Approval form with recipient typed by the person |
| Evaluation | `evaluation/`, `scripts/evaluate.py` | 28 tasks, plain-code checks, bootstrap intervals |

## Where "never sends" comes from

1. No code calls a send method. A test scans the source for send calls and fails if one appears.
2. Saving a draft needs an approval. The approval is a hash of the exact draft, so an edit after
   approval voids it.
3. The recipient must be set by the person. A job text cannot supply it.
4. Google has no drafts-only permission, so the OAuth scope itself would allow sending. Points
   1 to 3 are what protect, not the scope.

## What the safety test proves

A planner that is completely fooled by an injected job text (it calls the draft tool with the
attacker's address) still cannot save anything. The protection does not depend on the model
behaving well.

## Known limits

- Token budget is an estimate (characters divided by 4), not the provider's count.
- The guard is rules, with the limits listed in resume-guard's threat model.
- `Resume` schema is a copy of P3's.
- Job search is word overlap. P2's retrieval can replace it.
- v1 only. The supervisor and specialists (v2) are not built.
